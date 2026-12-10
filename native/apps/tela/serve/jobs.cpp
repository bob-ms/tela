#include "serve/internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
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

namespace h3::cli {
namespace {

namespace fs = std::filesystem;
using serve_detail::ArtifactFile;
using serve_detail::ArtifactLookup;
using serve_detail::Clock;
using serve_detail::DeleteResult;
using serve_detail::ImageArtifact;
using serve_detail::JobKind;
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

nlohmann::json format_job(const JobRecord& rec) {
  const double elapsed =
      !rec.has_started ? 0.0 : std::chrono::duration<double>((rec.has_ended ? rec.ended_tp : Clock::now()) - rec.started_tp).count();
  nlohmann::json j = {
      {"id", rec.id}, {"object", rec.kind == JobKind::image ? "image" : "video"}, {"model", rec.model}, {"status", status_text(rec.status)},
      {"progress", rec.progress}, {"created_at", rec.created_at},
      {"completed_at", rec.completed_at ? nlohmann::json(*rec.completed_at) : nlohmann::json(nullptr)},
      {"expires_at", rec.expires_at ? nlohmann::json(*rec.expires_at) : nlohmann::json(nullptr)},
      {"elapsed_s", std::round(elapsed * 1000.0) / 1000.0},
      {"size", rec.result ? (std::to_string(rec.result->width) + "x" + std::to_string(rec.result->height)) : rec.size_label},
      {"error", rec.error ? nlohmann::json({{"code", "server_error"}, {"message", *rec.error}}) : nlohmann::json(nullptr)},
  };
  if (rec.kind == JobKind::video) {
    const int frames = rec.result ? rec.result->frames : rec.spec.frames;
    const double seconds = rec.spec.seconds.value_or(double(frames) / k_default_video_fps);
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
  if (it->second->status != JobStatus::completed || !it->second->artifact) return {ArtifactLookup::Status::not_ready, nullptr, {}};
  return {ArtifactLookup::Status::ok, it->second->artifact, it->second->content_type};
}

DeleteResult serve_detail::ServerCore::delete_job(const std::string& id, JobKind kind) {
  {
    std::lock_guard<std::mutex> lk(jobs_mu);
    const auto it = jobs.find(id);
    if (it == jobs.end() || it->second->kind != kind) return DeleteResult::not_found;
    if (it->second->status == JobStatus::in_progress) {
      if (!backend.cancel) return DeleteResult::conflict;
      backend.cancel();
      it->second->cancelled = true;
    }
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
    const auto it = jobs.find(std::string(id));
    if (it == jobs.end() || it->second->kind != JobKind::video) {
      serve_detail::send_json(res, 404, serve_detail::openai_error(404, "video job not found: " + std::string(id), "id"));
      return;
    }
    rec = it->second;
  }
  res.status = 200;
  res.set_header("Cache-Control", "no-cache");
  auto last_ver = std::make_shared<std::uint64_t>(std::numeric_limits<std::uint64_t>::max());
  res.set_chunked_content_provider("text/event-stream", [this, rec = std::move(rec), last_ver](std::size_t, httplib::DataSink& sink) {
    std::string payload;
    bool done = false;
    {
      std::unique_lock<std::mutex> lk(jobs_mu);
      events_cv.wait_for(lk, std::chrono::seconds(1), [&] {
        return worker_stop || rec->version != *last_ver || rec->status == JobStatus::completed || rec->status == JobStatus::failed;
      });
      if (worker_stop) { sink.done(); return true; }
      if (rec->version != *last_ver || rec->status == JobStatus::completed || rec->status == JobStatus::failed) {
        *last_ver = rec->version;
        const char* ev = rec->status == JobStatus::completed ? "completed" : rec->status == JobStatus::failed ? "failed" : "progress";
        payload = "event: " + std::string(ev) + "\ndata: " + format_job(*rec).dump() + "\n\n";
        done = (rec->status == JobStatus::completed || rec->status == JobStatus::failed);
      }
    }
    if (!payload.empty() && !sink.write(payload.data(), payload.size())) return false;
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

    const ProgressFn on_progress = [this, rec](int pct) {
      {
        std::lock_guard lk(jobs_mu);
        if (rec->cancelled) backend.cancel();
        if (rec->status == JobStatus::in_progress) { rec->progress = std::clamp(pct, 1, 99); ++rec->version; }
      }
      events_cv.notify_all();
    };
    auto finish = [&](std::optional<RenderResult> res, std::shared_ptr<ArtifactFile> art, std::optional<std::string> err) {
      rec->temp_inputs.clear();
      {
        std::lock_guard<std::mutex> lk(jobs_mu);
        if (err || rec->cancelled) {
          art.reset();
          rec->status = JobStatus::failed;
          rec->error = err ? std::move(*err) : std::string("cancelled");
        } else {
          rec->artifact = std::move(art), rec->result = std::move(res);
          rec->status = JobStatus::completed, rec->progress = 100;
        }
        rec->completed_at = unix_now();
        if (backend.job_ttl_s > 0) rec->expires_at = *rec->completed_at + backend.job_ttl_s;
        rec->ended_tp = Clock::now(), rec->has_ended = true, ++rec->version;
        running_job.reset();
      }
      events_cv.notify_all();
    };
    try {
      auto art = std::make_shared<ArtifactFile>(rec->output_path);
      if (!backend.render) throw std::runtime_error("render backend not configured");
      RenderResult res = backend.render(rec->spec, on_progress);
      art->bytes = fs::file_size(rec->output_path);
      renders.fetch_add(1, std::memory_order_relaxed);
      finish(std::move(res), std::move(art), std::nullopt);
    } catch (const std::exception& e) { finish(std::nullopt, nullptr, e.what()); }
    catch (...) { finish(std::nullopt, nullptr, std::string("unknown render error")); }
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
