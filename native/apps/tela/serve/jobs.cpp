#include "serve/internal.h"
#include "core/log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli {
namespace {

namespace fs = std::filesystem;
using serve_detail::ArtifactFile;
using serve_detail::ArtifactLookup;
using serve_detail::Clock;
using serve_detail::DeleteResult;
using serve_detail::ImageArtifact;
using serve_detail::JobKind;
using serve_detail::RemixSource;
using serve_detail::ServerCore;
using serve_detail::JobStatus;
using serve_detail::JobRecord;

const char* status_text(JobStatus st) noexcept {
  static constexpr const char* k_names[] = {"queued", "in_progress", "completed", "failed"};
  return k_names[static_cast<std::size_t>(st)];
}

std::string format_seconds_str(double sec) {
  if (!(sec > 0.0)) return "0";
  const double rounded = std::round(sec);
  return std::abs(sec - rounded) < 0.05 ? std::to_string(static_cast<long long>(rounded)) : std::format("{:.2f}", sec);
}

nlohmann::json format_job(const JobRecord& rec, bool force_cancelled = false) {
  const JobStatus eff_status = force_cancelled ? JobStatus::failed : rec.status;
  const bool video = rec.kind == JobKind::video;
  const std::string size_str =
      (rec.result && rec.result->width > 0 && rec.result->height > 0)
          ? (std::to_string(rec.result->width) + "x" + std::to_string(rec.result->height))
          : (!rec.size_label.empty() || !video ? rec.size_label : std::string(k_default_video_size));
  const double elapsed =
      !rec.has_started ? 0.0 : std::chrono::duration<double>((rec.has_ended ? rec.ended_tp : Clock::now()) - rec.started_tp).count();
  const nlohmann::json err_json =
      rec.error ? nlohmann::json({{"code", "server_error"}, {"message", *rec.error}})
                : (force_cancelled ? nlohmann::json({{"code", "server_error"}, {"message", "cancelled"}}) : nlohmann::json(nullptr));
  nlohmann::json j = {
      {"id", rec.id}, {"object", video ? "video" : "image"}, {"model", rec.model}, {"status", status_text(eff_status)},
      {"progress", rec.progress}, {"created_at", rec.created_at},
      {"completed_at", rec.completed_at ? nlohmann::json(*rec.completed_at) : nlohmann::json(nullptr)},
      {"expires_at", rec.expires_at ? nlohmann::json(*rec.expires_at) : nlohmann::json(nullptr)},
      {"elapsed_s", std::round(elapsed * 1000.0) / 1000.0},
      {"size", size_str},
      {"error", err_json},
  };
  if (video) {
    const int frames = rec.result ? rec.result->frames : rec.spec.frames;
    const double fps = rec.fps > 0.0 ? rec.fps : double(k_default_video_fps);
    const double seconds =
        rec.spec.seconds ? *rec.spec.seconds : (frames > 0 ? double(frames) / fps : double(k_default_video_seconds));
    j["prompt"] = rec.spec.prompt;
    j["frames"] = frames;
    j["seconds"] = format_seconds_str(seconds);
    j["remixed_from_video_id"] = rec.remixed_from_video_id ? nlohmann::json(*rec.remixed_from_video_id) : nlohmann::json(nullptr);
  }
  if (rec.result) {
    j["width"] = rec.result->width, j["height"] = rec.result->height;
    serve_detail::add_face_mask_report(j, rec.result->face_masks);
    j["tela"] = {{"wall_ms", rec.result->wall_ms}, {"dit_ms", rec.result->dit_ms}, {"encode_ms", rec.result->encode_ms},
                 {"decode_ms", rec.result->decode_ms}, {"io_ms", rec.result->io_ms}, {"cache_hit", rec.result->cache_hit}};
  }
  return j;
}

bool evict_one_finished_locked(ServerCore& core) {
  for (auto it = core.job_order.begin(); it != core.job_order.end(); ++it) {
    const auto jt = core.jobs.find(*it);
    if (jt != core.jobs.end() && (jt->second->status == JobStatus::completed || jt->second->status == JobStatus::failed)) {
      core.jobs.erase(jt);
      core.job_order.erase(it);
      return true;
    }
  }
  return false;
}

void reap_expired_locked(ServerCore& core) {
  const std::int64_t now = unix_now();
  for (auto it = core.job_order.begin(); it != core.job_order.end();) {
    const auto jt = core.jobs.find(*it);
    if (jt != core.jobs.end() && (jt->second->status == JobStatus::completed || jt->second->status == JobStatus::failed) &&
        jt->second->expires_at && *jt->second->expires_at <= now) {
      core.jobs.erase(jt);
      it = core.job_order.erase(it);
    } else ++it;
  }
  if (core.backend.max_work_mb > 0) {
    const std::uint64_t cap = static_cast<std::uint64_t>(core.backend.max_work_mb) << 20;
    auto total_bytes = [&] {
      std::uint64_t sum = 0;
      for (const auto& [_, rec] : core.jobs) if (rec->artifact) sum += rec->artifact->bytes;
      return sum;
    };
    while (total_bytes() > cap && evict_one_finished_locked(core)) {}
  }
}

}

std::pair<int, int> serve_detail::ServerCore::count_active_jobs() {
  std::lock_guard<std::mutex> lk(jobs_mu);
  return {static_cast<int>(queue.size()), running_job ? 1 : 0};
}

std::optional<nlohmann::json> serve_detail::ServerCore::enqueue_job(const std::shared_ptr<JobRecord>& rec) {
  nlohmann::json reply;
  {
    std::lock_guard<std::mutex> lk(jobs_mu);
    reap_expired_locked(*this);
    while (jobs.size() >= backend.max_video_jobs) {
      if (!evict_one_finished_locked(*this)) return std::nullopt;
    }
    reply = format_job(*rec);
    jobs.emplace(rec->id, rec);
    job_order.push_back(rec->id);
    queue.push_back(rec->id);
  }
  jobs_cv.notify_one();
  return reply;
}

std::vector<nlohmann::json> serve_detail::ServerCore::list_videos(bool asc) {
  std::vector<nlohmann::json> ordered;
  std::lock_guard<std::mutex> lk(jobs_mu);
  reap_expired_locked(*this);
  if (asc) {
    for (const std::string& id : job_order)
      if (const auto it = jobs.find(id); it != jobs.end() && it->second->kind == JobKind::video) ordered.push_back(format_job(*it->second));
  } else {
    for (auto it = job_order.rbegin(); it != job_order.rend(); ++it)
      if (const auto jt = jobs.find(*it); jt != jobs.end() && jt->second->kind == JobKind::video) ordered.push_back(format_job(*jt->second));
  }
  return ordered;
}

std::optional<nlohmann::json> serve_detail::ServerCore::get_job(const std::string& id, JobKind kind) {
  std::lock_guard<std::mutex> lk(jobs_mu);
  reap_expired_locked(*this);
  const auto it = jobs.find(id);
  if (it == jobs.end() || it->second->kind != kind) return std::nullopt;
  return format_job(*it->second);
}

ArtifactLookup serve_detail::ServerCore::get_job_artifact(const std::string& id, JobKind kind) {
  std::lock_guard<std::mutex> lk(jobs_mu);
  reap_expired_locked(*this);
  const auto it = jobs.find(id);
  if (it == jobs.end() || it->second->kind != kind) return {ArtifactLookup::Status::not_found, nullptr, {}};
  if (it->second->status == JobStatus::failed) return {ArtifactLookup::Status::failed, nullptr, {}};
  if (it->second->status != JobStatus::completed || !it->second->artifact) return {ArtifactLookup::Status::not_ready, nullptr, {}};
  return {ArtifactLookup::Status::ok, it->second->artifact, it->second->content_type};
}

std::shared_ptr<const serve_detail::JobPreview> serve_detail::ServerCore::get_job_preview(const std::string& id, JobKind kind) {
  std::lock_guard lk(jobs_mu);
  reap_expired_locked(*this);
  const auto it = jobs.find(id);
  if (it == jobs.end() || it->second->kind != kind) return {};
  return it->second->preview;
}

RemixSource serve_detail::ServerCore::get_video_remix_source(const std::string& id) {
  std::lock_guard<std::mutex> lk(jobs_mu);
  reap_expired_locked(*this);
  const auto it = jobs.find(id);
  if (it == jobs.end() || it->second->kind != JobKind::video) return {ArtifactLookup::Status::not_found};
  const JobRecord& rec = *it->second;
  if (rec.status == JobStatus::failed) return {ArtifactLookup::Status::failed};
  if (rec.status != JobStatus::completed || !rec.artifact) return {ArtifactLookup::Status::not_ready};
  return {ArtifactLookup::Status::ok, rec.artifact, rec.spec.model, rec.spec.size,
          rec.spec.width, rec.spec.height, rec.spec.frames, rec.spec.seconds};
}

DeleteResult serve_detail::ServerCore::delete_job(const std::string& id, JobKind kind) {
  {
    std::lock_guard<std::mutex> lk(jobs_mu);
    reap_expired_locked(*this);
    const auto it = jobs.find(id);
    if (it == jobs.end() || it->second->kind != kind) return DeleteResult::not_found;
    if (it->second->status == JobStatus::in_progress) {
      if (!backend.cancel) return DeleteResult::conflict;
      backend.cancel();
    }
    it->second->cancel_requested = Clock::now();
    ++it->second->version;
    jobs.erase(it);
    queue.erase(std::remove(queue.begin(), queue.end(), id), queue.end());
    job_order.erase(std::remove(job_order.begin(), job_order.end(), id), job_order.end());
  }
  events_cv.notify_all();
  return DeleteResult::ok;
}

void serve_detail::ServerCore::handle_video_events(httplib::Response& res, std::string_view id) {
  std::shared_ptr<JobRecord> rec;
  {
    std::lock_guard<std::mutex> lk(jobs_mu);
    reap_expired_locked(*this);
    const auto it = jobs.find(std::string(id));
    if (it == jobs.end() || it->second->kind != JobKind::video) {
      serve_detail::send_json(res, 404, serve_detail::openai_error(404, "video job not found: " + std::string(id), "id"));
      return;
    }
    rec = it->second;
  }
  res.status = 200;
  res.set_header("Cache-Control", "no-cache");
  struct Cursor { std::uint64_t job = std::numeric_limits<std::uint64_t>::max(), preview = 0; };
  auto cursor = std::make_shared<Cursor>();
  res.set_chunked_content_provider("text/event-stream", [this, rec = std::move(rec), cursor](std::size_t, httplib::DataSink& sink) {
    if (!sink.is_writable()) return false;
    std::string payload;
    bool done = false;
    {
      std::unique_lock<std::mutex> lk(jobs_mu);
      events_cv.wait_for(lk, std::chrono::milliseconds(100), [&] {
        return worker_stop || rec->cancel_requested || rec->version != cursor->job;
      });
      if (worker_stop) { sink.done(); return true; }
      const bool finished = rec->status == JobStatus::completed || rec->status == JobStatus::failed;
      if (rec->cancel_requested && !finished) {
        payload = "event: failed\ndata: " + format_job(*rec, true).dump() + "\n\n";
        done = true;
      } else if (rec->version != cursor->job) {
        cursor->job = rec->version;
        if (!rec->cancel_requested && rec->preview_version != cursor->preview) {
          cursor->preview = rec->preview_version;
          const nlohmann::json preview{{"step", rec->preview->step}, {"total", rec->preview->total},
                                       {"url", "/v1/videos/" + rec->id + "/preview"}};
          payload = "event: preview\ndata: " + preview.dump() + "\n\n";
        }
        const char* ev = rec->status == JobStatus::completed ? "completed" : rec->status == JobStatus::failed ? "failed" : "progress";
        payload += "event: " + std::string(ev) + "\ndata: " + format_job(*rec).dump() + "\n\n";
        done = finished;
      }
    }
    if (payload.empty()) {
      static constexpr char k_keepalive[] = ": keepalive\n\n";
      if (!sink.write(k_keepalive, sizeof(k_keepalive) - 1)) return false;
      return true;
    }
    if (!sink.write(payload.data(), payload.size())) return false;
    if (done) sink.done();
    return true;
  });
}

void serve_detail::ServerCore::store_image_artifact(const std::string& id, std::shared_ptr<ArtifactFile> file, std::string content_type) {
  std::lock_guard<std::mutex> lk(img_mu);
  images[id] = ImageArtifact{std::move(file), std::move(content_type)};
  image_order.push_back(id);
  while (image_order.size() > backend.max_image_artifacts) {
    images.erase(image_order.front());
    image_order.pop_front();
  }
}

std::optional<ImageArtifact> serve_detail::ServerCore::find_image_artifact(const std::string& id) {
  std::lock_guard<std::mutex> lk(img_mu);
  if (auto it = images.find(id); it != images.end()) return it->second;
  return std::nullopt;
}

RenderResult serve_detail::ServerCore::render_sync(const RenderSpec& spec) {
  std::lock_guard lane(render_lane);
  if (!backend.render) throw std::runtime_error("render backend not configured");
  return backend.render(spec, {});
}

void serve_detail::ServerCore::run_job_worker() {
  while (true) {
    std::shared_ptr<JobRecord> rec;
    {
      std::unique_lock<std::mutex> lk(jobs_mu);
      jobs_cv.wait_for(lk, std::chrono::seconds(5), [&] { return worker_stop || !queue.empty(); });
      reap_expired_locked(*this);
      if (worker_stop) return;
      if (queue.empty()) continue;
    }
    std::unique_lock lane(render_lane);
    {
      std::lock_guard lk(jobs_mu);
      if (worker_stop) return;
      if (queue.empty()) continue;
      const std::string id = std::move(queue.front());
      queue.pop_front();
      const auto it = jobs.find(id);
      if (it == jobs.end()) continue;
      rec = running_job = it->second;
      rec->status = JobStatus::in_progress, rec->progress = 1, ++rec->version;
      rec->started_tp = Clock::now(), rec->has_started = true;
    }
    events_cv.notify_all();

    PreviewEncoder encoder;
    int preview_steps = 0;
    bool logged_preview_error = false;
    double preview_ms = 0., preview_max_ms = 0.;
    const ProgressFn on_progress = [&](int pct, const tela_progress_event* step) {
      std::shared_ptr<const JobPreview> preview;
      if (step) {
        const auto start = Clock::now();
        try { preview = encoder.encode(*step); }
        catch (const std::exception& e) {
          if (!std::exchange(logged_preview_error, true)) log("[tela:perf:warn]", e.what());
        }
        if (preview) {
          const double ms = since_ms(start);
          ++preview_steps;
          preview_ms += ms;
          preview_max_ms = std::max(ms, preview_max_ms);
        }
      }
      {
        std::lock_guard lk(jobs_mu);
        if (rec->cancel_requested) { backend.cancel(); return; }
        if (preview) {
          rec->preview = std::move(preview);
          ++rec->preview_version;
        }
        rec->progress = std::clamp(pct, rec->progress, 99);
        ++rec->version;
      }
      events_cv.notify_all();
    };
    auto finish = [&](std::optional<RenderResult> res, std::shared_ptr<ArtifactFile> art, std::optional<std::string> err) {
      rec->temp_inputs.clear();
      {
        std::unique_lock lk(jobs_mu);
        if (rec->cancel_requested && backend.free_vram) {
          const double cancel_ms = since_ms(*rec->cancel_requested);
          const auto release_start = Clock::now();
          lk.unlock();
          try {
            backend.free_vram(false);
            std::fprintf(stderr, "[tela:perf] job=%s cancel_ms=%.3f release_ms=%.3f\n",
                         rec->id.c_str(), cancel_ms, since_ms(release_start));
          } catch (const std::exception& e) { log("serve", std::format("cancel VRAM release failed: {}", e.what())); }
          lk.lock();
        }
        const std::int64_t now = unix_now();
        if (err || rec->cancel_requested) {
          art.reset();
          rec->status = JobStatus::failed;
          rec->error = rec->cancel_requested ? std::string("cancelled") : std::move(*err);
        } else {
          rec->artifact = std::move(art), rec->result = std::move(res);
          rec->status = JobStatus::completed, rec->progress = 100;
          rec->completed_at = now;
        }
        if (backend.job_ttl_s > 0) rec->expires_at = now + backend.job_ttl_s;
        rec->ended_tp = Clock::now(), rec->has_ended = true, ++rec->version;
        running_job.reset();
      }
      events_cv.notify_all();
    };
    auto log_job_error = [&](std::string_view job_id, std::string_view msg) {
      if (backend.log_format == "json") {
        const std::string line =
            nlohmann::json{{"ts", unix_now()}, {"event", "video_job_failed"}, {"job_id", job_id}, {"error", msg}}
                .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
            "\n";
        write_stderr_locked(line);
      } else {
        write_stderr_locked(std::format("tela serve: video job {} failed: {}\n", job_id, msg));
      }
    };
    try {
      auto art = std::make_shared<ArtifactFile>(rec->output_path);
      if (!backend.render) throw std::runtime_error("render backend not configured");
      RenderResult res = backend.render(rec->spec, on_progress);
      art->bytes = fs::file_size(rec->output_path);
      renders.fetch_add(1, std::memory_order_relaxed);
      finish(std::move(res), std::move(art), std::nullopt);
    } catch (const std::exception& e) {
      log_job_error(rec->id, e.what());
      finish(std::nullopt, nullptr, e.what());
    } catch (...) {
      log_job_error(rec->id, "unknown render error");
      finish(std::nullopt, nullptr, std::string("unknown render error"));
    }
    if (preview_steps > 0)
      std::fprintf(stderr, "[tela:perf] job=%s preview_steps=%d preview_mean_ms=%.3f preview_max_ms=%.3f\n",
                   rec->id.c_str(), preview_steps, preview_ms / preview_steps, preview_max_ms);
  }
}

void serve_detail::ServerCore::stop_worker() noexcept {
  { std::lock_guard<std::mutex> jlk(jobs_mu); worker_stop = true; }
  jobs_cv.notify_all();
  events_cv.notify_all();
  if (worker.joinable()) worker.join();
  { std::lock_guard<std::mutex> jlk(jobs_mu); jobs.clear(); queue.clear(); job_order.clear(); }
  { std::lock_guard<std::mutex> ilk(img_mu); images.clear(); image_order.clear(); }
}

}
