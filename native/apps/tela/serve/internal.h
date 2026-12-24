#pragma once

#include "cli.h"
#include "serve.h"
#include "serve/preview.h"
#include "shots.h"

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace tela::cli {

namespace serve_detail {

using Clock = std::chrono::steady_clock;

struct ArtifactFile {
  std::filesystem::path path;
  std::uint64_t bytes = 0;
  ArtifactFile() = default;
  explicit ArtifactFile(std::filesystem::path p, std::uint64_t sz = 0) : path(std::move(p)), bytes(sz) {}
  ~ArtifactFile() noexcept {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  }
  ArtifactFile(const ArtifactFile&) = delete;
  ArtifactFile& operator=(const ArtifactFile&) = delete;
};

struct ImageArtifact {
  std::shared_ptr<ArtifactFile> file;
  std::string content_type;
};

enum class JobKind : std::uint8_t { video, image };
enum class JobStatus : std::uint8_t { queued, in_progress, completed, failed };
enum class DeleteResult : std::uint8_t { ok, not_found, conflict };
struct ArtifactLookup {
  enum class Status : std::uint8_t { ok, not_found, not_ready, failed } status = Status::not_found;
  std::shared_ptr<ArtifactFile> file;
  std::string content_type;
};
struct RemixSource {
  ArtifactLookup::Status status = ArtifactLookup::Status::not_found;
  std::shared_ptr<ArtifactFile> file;
  std::string model, size, preview;
  int width = 0, height = 0, frames = 0;
  std::optional<double> seconds;
};

struct JobRecord {
  std::string id, model, size_label, content_type;
  JobKind kind = JobKind::video;
  double fps = double(k_default_video_fps);
  JobStatus status = JobStatus::queued;
  int progress = 0;
  std::uint64_t version = 0;
  std::uint64_t preview_version = 0;
  std::shared_ptr<const JobPreview> preview;
  std::int64_t created_at = 0;
  std::optional<std::int64_t> completed_at, expires_at;
  std::optional<std::string> remixed_from_video_id, error;
  Clock::time_point started_tp{}, ended_tp{};
  bool has_started = false, has_ended = false;
  std::optional<Clock::time_point> cancel_requested;
  RenderSpec spec;
  std::vector<ShotEntry> shots;
  const engine::Family* family = nullptr;
  std::optional<RenderResult> result;
  std::shared_ptr<ArtifactFile> artifact;
  std::filesystem::path output_path;
  ScopedTempFiles temp_inputs;
};

struct RenderTicket {
  bool prev_vram_loaded = false;
  std::uint64_t start_epoch = 0;
};

inline double since_ms(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
nlohmann::json openai_error(int status, const std::string& message, std::optional<std::string> param = std::nullopt,
                            std::optional<std::string> code = std::nullopt);
void send_json(httplib::Response& res, int status, const nlohmann::json& body);
nlohmann::json parse_json_object(std::string_view body);
inline void add_face_mask_report(nlohmann::json& body, const std::optional<engine::FaceMaskReport>& report) {
  if (!report) return;
  body["faceCount"] = report->face_slots.size();
  body["faceSlots"] = report->face_slots;
  body["extraFaces"] = report->extra_faces;
}

struct ServerCore {
  RenderBackend backend;
  std::string bind_host;
  int bound_port = 0, max_workers = 32;
  std::filesystem::path work_dir;
  bool owns_work_dir = false;

  httplib::Server http;
  std::mutex stop_mu;
  std::condition_variable stop_cv;
  bool stopped = false;
  std::thread listen_thread;

  std::atomic<bool> ready{true}, draining{false};
  std::atomic<std::uint64_t> seq{0}, renders{0}, requests_total{0};

  std::mutex jobs_mu;
  std::condition_variable jobs_cv, events_cv, idle_cv;
  bool worker_stop = false;
  int active_sync_renders = 0;
  int active_video_renders = 0;
  bool vram_loaded = true;
  bool unload_in_progress = false;
  Clock::time_point last_idle_tp = Clock::now();
  std::uint64_t render_start_epoch = 0;
  std::map<std::string, std::shared_ptr<JobRecord>> jobs;
  std::deque<std::string> job_order, queue;
  std::thread worker;
  std::shared_ptr<JobRecord> running_job;
  std::mutex render_lane;

  mutable std::mutex model_mu;
  std::string default_model;

  std::mutex img_mu;
  std::map<std::string, ImageArtifact> images;
  std::deque<std::string> image_order;

  ServerCore(RenderBackend b, std::string h, int p, int workers);
  ~ServerCore() noexcept;

  void start_bg();
  void stop() noexcept;
  void register_routes();
  std::string current_default_model() const {
    std::lock_guard<std::mutex> lk(model_mu);
    return default_model;
  }
  void set_default_model(std::string model) {
    std::lock_guard<std::mutex> lk(model_mu);
    default_model = std::move(model);
  }

  std::pair<int, int> count_active_jobs();
  RenderTicket begin_sync_render();
  void end_sync_render(const RenderTicket& ticket, bool succeeded) noexcept;
  FreedVram free_vram_now(bool drop);
  bool is_vram_loaded();
  void on_ready_changed(bool is_ready);
  std::optional<nlohmann::json> enqueue_job(const std::shared_ptr<JobRecord>& rec);
  std::vector<nlohmann::json> list_videos(bool asc);
  std::optional<nlohmann::json> get_job(const std::string& id, JobKind kind = JobKind::video);
  ArtifactLookup get_job_artifact(const std::string& id, JobKind kind = JobKind::video);
  std::shared_ptr<const JobPreview> get_job_preview(const std::string& id, JobKind kind);
  RemixSource get_video_remix_source(const std::string& id);
  DeleteResult delete_job(const std::string& id, JobKind kind = JobKind::video);
  void handle_video_events(httplib::Response& res, std::string_view id);
  void store_image_artifact(const std::string& id, std::shared_ptr<ArtifactFile> file, std::string content_type);
  std::optional<ImageArtifact> find_image_artifact(const std::string& id);
  RenderResult render_sync(const RenderSpec& spec);
  void run_job_worker();
  void stop_worker() noexcept;
};

struct SyncRenderGuard {
  ServerCore& core;
  RenderTicket ticket;
  bool succeeded = false;
  explicit SyncRenderGuard(ServerCore& c) : core(c), ticket(core.begin_sync_render()) {}
  ~SyncRenderGuard() noexcept { core.end_sync_render(ticket, succeeded); }
  void mark_succeeded() noexcept { succeeded = true; }
  SyncRenderGuard(const SyncRenderGuard&) = delete;
  SyncRenderGuard& operator=(const SyncRenderGuard&) = delete;
};
void check_serving_ready(const ServerCore& s);

namespace refmods {
void list(ServerCore& s, httplib::Response& res);
void show(ServerCore& s, httplib::Response& res, std::string_view id);
void create(ServerCore& s, const httplib::Request& req, httplib::Response& res);
void remove(ServerCore& s, httplib::Response& res, std::string_view id);
}

}

struct HttpServer::Impl : serve_detail::ServerCore {
  using ServerCore::ServerCore;
};

}
