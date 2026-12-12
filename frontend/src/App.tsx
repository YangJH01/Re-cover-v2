import { FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Download, History, ImagePlus, ListMusic, Lock, Moon, Music2, Search, Sun, Trash2, X } from "lucide-react";

import {
  absUrl,
  clearRenderHistory,
  createRenderJob,
  getRenderHistory,
  getRuntime,
  renderFile,
  getRenderJob,
  RenderStatusResponse,
  type MotionGuide,
  searchMusic,
  TrackItem
} from "./api";
import AudioControlBar from "./components/AudioControlBar";
import { CoverExample, Credit, ExampleCovers } from "./components/ExampleCovers";
import MarqueeText from "./components/MarqueeText";
import { MotionComparison } from "./components/MotionComparison";
import { MotionEditor } from "./components/MotionEditor";

interface HistoryItem {
  id: string;
  status: "queued" | "processing" | "completed" | "failed";
  trackId: string;
  albumId: string | null;
  title: string;
  artist: string;
  albumArtUrl: string | null;
  youtubeVideoId: string | null;
  youtubeEmbedUrl: string | null;
  videoUrl: string | null;
  thumbnailUrl: string | null;
  updatedAt: string;
}

function formatRelativeTime(updatedAt: string): string {
  const parsed = Date.parse(updatedAt);
  if (Number.isNaN(parsed)) return "-";
  const diffSec = Math.max(0, Math.floor((Date.now() - parsed) / 1000));
  if (diffSec < 60) return "방금 전";
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}분 전`;
  const diffHour = Math.floor(diffMin / 60);
  if (diffHour < 24) return `${diffHour}시간 전`;
  return "어제";
}

export default function App() {
  const [isDarkMode, setIsDarkMode] = useState(true);
  const [query, setQuery] = useState("");
  const [tracks, setTracks] = useState<TrackItem[]>([]);
  const [selectedTrack, setSelectedTrack] = useState<TrackItem | null>(null);
  const [job, setJob] = useState<RenderStatusResponse | null>(null);
  const [searchLoading, setSearchLoading] = useState(false);
  const [actionLoading, setActionLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [historyItems, setHistoryItems] = useState<HistoryItem[]>([]);
  const [displayProgress, setDisplayProgress] = useState(0);

  const [student, setStudent] = useState(false);
  const [canPick, setCanPick] = useState(false);
  const [examples, setExamples] = useState<CoverExample[]>([]);
  const [sample, setSample] = useState<CoverExample | null>(null);
  const sampleHistory = useRef(new Map<string, CoverExample>());
  const [sampleBusy, setSampleBusy] = useState(false);
  const [editing, setEditing] = useState(false);
  const localHistory = useRef(new Map<string, {file: File; guide?: MotionGuide}>());
  const original = job ? localHistory.current.get(job.job_id) : undefined;

  useEffect(() => {
    if (student && import.meta.env.VITE_PLAYER_DEMO === "1") {
      void fetch("./demo/index.json").then(response => {
        if (!response.ok) throw new Error("No local sample collection");
        return response.json();
      }).then(setExamples).catch(() => setExamples([]));
    }
  }, [student]);
  const [notice, setNotice] = useState("");
  const [audio, setAudio] = useState<{ name: string; url: string } | null>(null);
  const [showSource, setShowSource] = useState(false);
  const [comparing, setComparing] = useState(false);
  const automaticUrls = useRef(new WeakMap<File, string>());
  const [playing, setPlaying] = useState(true);
  const preview = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    void getRuntime().then(info => {
      setStudent(info.engine === "student");
      setCanPick(info.selection === "point");
      if (info.status === "degraded") setError("영상 생성기가 중지됐어요. 서버를 다시 실행해 주세요.");
    }).catch(() => setError("렌더 서버에 연결할 수 없어요."));
  }, []);

  useEffect(() => () => {
    if (audio?.url.startsWith("blob:")) URL.revokeObjectURL(audio.url);
  }, [audio]);

  useEffect(() => {
    const url = selectedTrack?.album_art_url;
    setShowSource(false);
    setComparing(false);
    if (url && window.matchMedia("(max-width:1023px)").matches) window.scrollTo({ top: 0, behavior: "smooth" });
    return () => {
      if (url?.startsWith("blob:")) URL.revokeObjectURL(url);
    };
  }, [selectedTrack?.album_art_url]);

  const createRequestInFlightRef = useRef(false);
  const selection = useRef(0);
  const sessionStartedAtRef = useRef<number>(Date.now());

  const isGenerating = sampleBusy || actionLoading || job?.status === "queued" || job?.status === "processing";
  const isRenderingLocked = isGenerating;

  const progressTarget = useMemo(() => {
    if (job?.status === "queued" || job?.status === "processing") {
      return Math.max(5, Math.min(99, job.progress));
    }
    if (actionLoading) {
      return 5;
    }
    if (job?.status === "completed") {
      return 100;
    }
    return 0;
  }, [actionLoading, job]);

  useEffect(() => {
    if (!isGenerating) {
      setDisplayProgress(progressTarget);
      return;
    }

    const interval = window.setInterval(() => {
      setDisplayProgress((prev) => {
        if (prev >= progressTarget) {
          return progressTarget;
        }
        const delta = progressTarget - prev;
        const step = Math.max(0.2, delta * 0.25);
        return Math.min(progressTarget, prev + step);
      });
    }, 80);

    return () => window.clearInterval(interval);
  }, [isGenerating, progressTarget]);

  const loadHistory = useCallback(async () => {
    try {
      const response = await getRenderHistory(6, false);
      setHistoryItems(
        response.items
          .filter((item) => {
            const updatedAtMs = Date.parse(item.updated_at);
            return Number.isFinite(updatedAtMs) && updatedAtMs >= sessionStartedAtRef.current;
          })
          .map((item) => ({
            id: item.job_id,
            status: item.status,
            trackId: item.track.track_id,
            albumId: item.track.album_id ?? null,
            title: item.track.title,
            artist: item.track.artist,
            albumArtUrl: absUrl(item.track.album_art_url ?? null),
            youtubeVideoId: item.track.youtube_video_id ?? null,
            youtubeEmbedUrl: item.track.youtube_embed_url ?? null,
            videoUrl: absUrl(item.result.video_url),
            thumbnailUrl: absUrl(item.result.thumbnail_url),
            updatedAt: item.updated_at
          }))
      );
    } catch {
      // Keep current UI state when history fetch fails.
    }
  }, []);

  useEffect(() => {
    if (!job) return;
    if (job.status === "completed" || job.status === "failed") return;

    let cancelled = false;
    const timer = window.setTimeout(async () => {
      try {
        const next = await getRenderJob(job.job_id);
        if (!cancelled) {
          setJob(next);
          setError(null);
        }
      } catch {
        if (!cancelled) {
          setError("진행 상태를 불러오지 못했어요. 다시 연결하고 있어요.");
          setJob({ ...job });
        }
      }
    }, 500);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [job]);

  useEffect(() => {
    if (!job || job.status !== "completed") return;
    void loadHistory();
  }, [job?.job_id, job?.status, loadHistory]);

  const handleSearchSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (isRenderingLocked) return;

    const term = query.trim();
    if (!term) {
      setTracks([]);
      return;
    }

    try {
      setSearchLoading(true);
      setError(null);
      const data = await searchMusic(term, 3);
      setTracks(data.items);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSearchLoading(false);
    }
  };

  const requestRenderForTrack = async (track: TrackItem | File, example?: CoverExample, guide?: MotionGuide) => {
    if (createRequestInFlightRef.current) return;

    try {
      createRequestInFlightRef.current = true;
      selection.current++;
      setActionLoading(true);
      setError(null);
      setJob(null);
      setNotice("");
      setShowSource(false);
      setComparing(false);
      const created = track instanceof File ? await renderFile(track, guide) : await createRenderJob({
        track_id: track.track_id, album_id: track.album_id ?? null, title: track.title,
        artist: track.artist, album_art_url: track.album_art_url, youtube_video_id: track.youtube_video_id
      });
      if (example) sampleHistory.current.set(created.job_id, example);
      if (track instanceof File) {
        const recent = localHistory.current;
        recent.set(created.job_id, { file: track, guide });
        while (recent.size > 6) {
          const oldest = recent.keys().next().value!;
          recent.delete(oldest);
          sampleHistory.current.delete(oldest);
        }
      }
      setNotice(created.cache_hit ? "이전에 만든 영상을 불러왔어요." :
        created.joined ? "같은 표지의 진행 중인 작업을 공유했어요." : "이 PC에서 만든 영상 · 6초 · 24 fps");
      const current = await getRenderJob(created.job_id);
      setJob(current);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setActionLoading(false);
      createRequestInFlightRef.current = false;
    }
  };

  const handleExample = async (example: CoverExample) => {
    if (isRenderingLocked || createRequestInFlightRef.current) return;
    setSampleBusy(true);
    try {
      const response = await fetch(example.file);
      if (!response.ok) throw new Error("예시 표지를 읽을 수 없습니다.");
      const blob = await response.blob();
      const file = new File([blob], example.title + (blob.type === "image/png" ? ".png" : ".jpg"), { type: blob.type });
      setSample(example);
      setSelectedTrack({
        track_id: "sample-" + example.file, title: example.title, artist: example.artist,
        album_art_url: example.file, youtube_video_id: null, youtube_embed_url: null, score: 0
      });
      await requestRenderForTrack(file, example);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSampleBusy(false);
    }
  };

  const handleFile = async (file: File) => {
    if (isRenderingLocked || createRequestInFlightRef.current) return;
    setSample(null);
    setSelectedTrack({
      track_id: "local", title: file.name, artist: "내 파일",
      album_art_url: URL.createObjectURL(file), youtube_video_id: null, youtube_embed_url: null, score: 0
    });
    await requestRenderForTrack(file);
  };

  const handleSelectTrack = (track: TrackItem) => {
    if (isRenderingLocked || createRequestInFlightRef.current) {
      return;
    }

    const isSameTrack = selectedTrack?.track_id === track.track_id;
    const isCurrentJobTrack = job?.track.track_id === track.track_id;
    if (isSameTrack && isCurrentJobTrack && job?.status !== "failed") {
      return;
    }

    setSample(null);
    setSelectedTrack(track);
    void requestRenderForTrack(track);
  };

  const handleSelectHistory = async (item: HistoryItem) => {
    if (isRenderingLocked || createRequestInFlightRef.current) {
      return;
    }

    // A late history response must never pair one cover with a different video.
    const requested = ++selection.current;
    setJob(null);
    setError(null);
    const recent = localHistory.current.get(item.id);
    const restoredTrack: TrackItem = {
      track_id: item.trackId,
      album_id: item.albumId,
      title: item.title,
      artist: item.artist,
      album_art_url: recent ? URL.createObjectURL(recent.file) : item.albumArtUrl ?? "",
      youtube_video_id: item.youtubeVideoId,
      youtube_embed_url: item.youtubeEmbedUrl,
      score: 1
    };
    setNotice(recent ? "최근 만든 영상" : "");
    setSample(sampleHistory.current.get(item.id) ?? null);
    setSelectedTrack(restoredTrack);

    try {
      const latest = await getRenderJob(item.id);
      if (requested === selection.current) setJob(latest);
    } catch {
      if (requested !== selection.current) return;
      if (item.status === "completed") {
        setJob({
          job_id: item.id,
          status: "completed",
          phase: "done",
          progress: 100,
          queue_position: 0,
          estimated_wait_sec: 0,
          track: {
            track_id: item.trackId,
            title: item.title,
            artist: item.artist,
            album_id: item.albumId,
            album_art_url: item.albumArtUrl,
            youtube_video_id: item.youtubeVideoId,
            youtube_embed_url: item.youtubeEmbedUrl
          },
          result: {
            video_url: item.videoUrl,
            thumbnail_url: item.thumbnailUrl,
            cache_key: null
          },
          error: {
            code: null,
            message: null
          }
        });
      } else {
        setError("이전 작업을 불러오지 못했어요.");
      }
    }
  };

  const handleClearHistory = async () => {
    if (isRenderingLocked) {
      return;
    }

    try {
      selection.current++;
      await clearRenderHistory(false);
      setHistoryItems([]);
      sampleHistory.current.clear();
      localHistory.current.clear();
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const live2dVideoUrl = job?.status === "completed" ? absUrl(job.result.video_url) : null;
  useEffect(() => {
    if (live2dVideoUrl && original && !original.guide) {
      automaticUrls.current.set(original.file, live2dVideoUrl);
    }
  }, [live2dVideoUrl, original]);

  const showExamples = examples.length > 0 && tracks.length === 0;
  const featured = !selectedTrack ? examples[0] : null;

  const theme = {
    bg: isDarkMode ? "bg-[#121212]" : "bg-[#F2F4F8]",
    text: isDarkMode ? "text-white" : "text-slate-900",
    subText: isDarkMode ? "text-gray-400" : "text-slate-500",
    cardBg: isDarkMode ? "bg-[#1e1e1e]" : "bg-white",
    cardBorder: isDarkMode ? "border-white/5" : "border-slate-200/70",
    inputBg: isDarkMode ? "bg-[#121212]" : "bg-slate-50",
    hoverBg: isDarkMode ? "hover:bg-[#252525]" : "hover:bg-slate-100",
    playerBg: isDarkMode ? "bg-black/80 border-white/10" : "bg-white/80 border-slate-200",
    shadow: isDarkMode ? "shadow-xl shadow-black/20" : "shadow-md shadow-slate-300/30"
  };

  return (
    <div
      className={`min-h-screen overflow-x-hidden transition-colors duration-500 ${theme.bg} ${theme.text} selection:bg-blue-500 selection:text-white`}
    >
      <div className="mx-auto flex min-h-screen w-full max-w-[1600px] flex-col px-4 pb-28 pt-4 sm:px-6 lg:px-8">
        <div className="flex flex-1 flex-col gap-6 lg:flex-row lg:overflow-hidden">
          <div className="w-full shrink-0 lg:w-[48%] xl:w-[560px]">
            <div
              className={`relative flex flex-col overflow-hidden rounded-3xl border p-4 transition-colors duration-500 sm:p-6 ${theme.cardBg} ${theme.cardBorder} ${theme.shadow}`}
            >
              <div className="mb-5 flex items-center justify-between">
                <h2 className={`text-xs font-bold uppercase tracking-widest ${theme.subText}`}>{student ? "Re:cover   /   CPU" : "Live 2D Generation"}</h2>
                <div className="flex items-center gap-2">
                  <span className={`h-2 w-2 rounded-full ${isGenerating ? "animate-pulse bg-blue-500" : "bg-green-500"}`} />
                  <span className="text-xs font-medium text-blue-500">{isGenerating ? "생성 중" : featured ? "미리 만든 예시" : live2dVideoUrl ? "생성 완료" : "준비됨"}</span>
                </div>
              </div>

              <div className="relative mx-auto aspect-square w-full max-w-[min(512px,80vw)] overflow-hidden rounded-2xl bg-gradient-to-br from-gray-800 to-black shadow-lg">
                {live2dVideoUrl ? (
                  <video
                    autoPlay
                    loop
                    muted
                    playsInline
                    ref={preview}
                    poster={selectedTrack?.album_art_url}
                    onPlay={() => setPlaying(true)}
                    onPause={() => setPlaying(false)}
                    onError={() => setError("영상을 재생할 수 없습니다.")}
                    src={live2dVideoUrl}
                    className="h-full w-full object-contain"
                    aria-label="Live2D render result"
                  />
                ) : selectedTrack ? (
                  <img
                    src={selectedTrack.album_art_url}
                    alt={`${selectedTrack.title} album art`}
                    className="h-full w-full object-contain"
                    loading="lazy"
                  />
                ) : featured ? (
                  <video autoPlay muted loop playsInline className="h-full w-full object-contain"
                    poster={featured.file} src="./demo/preview.mp4" aria-label="미리 만든 예시" />
                ) : (
                  <div className="absolute inset-0 flex items-center justify-center">
                    <div className="flex h-full items-center justify-center gap-1 opacity-60">
                      {Array.from({ length: 20 }).map((_, index) => (
                        <div
                          key={index}
                          className="h-8 w-2 animate-pulse rounded-full bg-white"
                          style={{
                            height: `${Math.random() * 60 + 20}%`,
                            animationDelay: `${index * 0.05}s`,
                            animationDuration: "1s"
                          }}
                        />
                      ))}
                    </div>
                  </div>
                )}

                {showSource && selectedTrack && live2dVideoUrl && (
                  <img src={selectedTrack.album_art_url} alt="원본 표지" className="absolute inset-0 h-full w-full bg-black object-contain" />
                )}
                {comparing && selectedTrack && live2dVideoUrl && (
                  <MotionComparison reference={preview} image={selectedTrack.album_art_url}
                    edited={!!original?.guide} automatic={original?.guide ? automaticUrls.current.get(original.file) : undefined} />
                )}
                {isGenerating && (
                  <div className="absolute inset-0 z-10 flex flex-col items-center justify-center bg-black/60 backdrop-blur-sm transition-all duration-500">
                    <div className="mb-4 h-16 w-16 animate-spin rounded-full border-4 border-blue-500/30 border-t-blue-500" />
                    <h3 className="mb-1 text-xl font-bold text-white">{student ? ({
                      queued: "순서를 기다리고 있어요", preparing: "모델을 준비하고 있어요", prompting: "움직일 영역을 찾고 있어요",
                      sampling: "프레임을 만들고 있어요", assembling: "영상을 확인하고 있어요", postprocessing: "저장하고 있어요",
                      done: "완료", error: "실패"
                    })[job?.phase ?? "preparing"] : "Generating..."}</h3>
                    <p className="mb-4 text-sm text-gray-300">{student ? "음악은 계속 들을 수 있어요." : "안정성을 위해 다른 조작이 잠깁니다"}</p>
                    <div className="h-1.5 w-48 overflow-hidden rounded-full bg-gray-700">
                      <div className="h-full bg-blue-500 transition-all duration-300 ease-out" style={{ width: `${displayProgress}%` }} />
                    </div>
                    <span className="mt-2 font-mono text-xs text-blue-400">{Math.round(displayProgress)}%</span>
                  </div>
                )}
              </div>

              {student && live2dVideoUrl && (
                <div className="mt-4 flex flex-wrap items-center justify-center gap-2 text-sm">
                  <button type="button" className="rounded-lg border border-blue-500/40 px-3 py-2"
                    aria-pressed={showSource} onClick={() => { setComparing(false); setShowSource(v => !v); }}>{showSource ? "영상 보기" : "원본 보기"}</button>
                  <button type="button" aria-pressed={comparing}
                    className="rounded-lg border border-blue-500/40 px-3 py-2 aria-pressed:bg-blue-600 aria-pressed:text-white"
                    onClick={() => { setShowSource(false); setComparing(v => !v); }}>{comparing ? "비교 닫기" : "밀어서 비교"}</button>
                  <button type="button" className="rounded-lg border border-blue-500/40 px-3 py-2"
                    disabled={showSource} onClick={() => {
                      const video = preview.current;
                      if (!video) return;
                      if (video.paused) void video.play(); else video.pause();
                    }}>{playing ? "일시정지" : "재생"}</button>
                  {original && <button type="button" className="rounded-lg border border-blue-500/40 px-3 py-2" disabled={isRenderingLocked}
                    onClick={() => setEditing(true)}>움직임 지정</button>}
                  <a href={live2dVideoUrl} download="cover.mp4" className="flex items-center gap-1 rounded-lg bg-blue-600 px-3 py-2 text-white">
                    <Download size={16} /> MP4
                  </a>
                </div>
              )}
              {editing && original && <MotionEditor file={original.file} initial={original.guide}
                selectionJob={canPick ? job?.job_id : undefined}
                onClose={() => setEditing(false)} onApply={guide => {
                  setEditing(false);
                  void requestRenderForTrack(original.file, sample ?? undefined, guide);
                }} />}
              {student && notice && <p className={`mt-3 text-center text-xs ${theme.subText}`} role="status">{original?.guide ? "직접 지정 · " : ""}{notice}</p>}
              {job?.status === "failed" && <p role="alert" className="mt-3 text-sm text-rose-400">{job.error.message || "생성에 실패했습니다."}</p>}
              <div className="mx-auto mt-4 w-full max-w-[512px]">
                <MarqueeText
                  text={selectedTrack?.title ?? featured?.title ?? (student ? "표지를 선택하세요" : "노래를 선택하세요")}
                  className={`text-2xl font-bold sm:text-3xl ${theme.text}`}
                  containerClassName="max-w-full h-10 sm:h-12 flex items-center"
                  pauseOnHover={false}
                />
                {featured || sample ? <Credit cover={(featured || sample)!} /> : <MarqueeText
                  text={selectedTrack?.artist ?? "아티스트"}
                  className={`text-base font-medium sm:text-lg ${theme.subText}`}
                  containerClassName="max-w-full h-7 sm:h-8 flex items-center"
                  pauseOnHover={false}
                />}
              </div>
            </div>
          </div>

          <div className="relative flex min-w-0 flex-1 flex-col gap-4">
            <section
              className={`relative rounded-2xl border p-4 transition-all duration-500 ${theme.cardBg} ${theme.cardBorder} ${theme.shadow} ${
                isGenerating ? "opacity-50" : ""
              }`}
            >
              <button
                onClick={() => setIsDarkMode((prev) => !prev)}
                className={`absolute right-1 top-1 z-20 flex cursor-pointer items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-bold transition-all duration-300 ${
                  isDarkMode
                    ? "border-white/10 bg-white/10 text-white hover:bg-white/20"
                    : "border-slate-200 bg-slate-100 text-slate-900 hover:bg-slate-200"
                }`}
                aria-label="Toggle theme"
              >
                {isDarkMode ? (
                  <>
                    <Sun className="h-4 w-4 text-yellow-400" />
                    <span>Light Mode</span>
                  </>
                ) : (
                  <>
                    <Moon className="h-4 w-4 text-slate-600" />
                    <span>Dark Mode</span>
                  </>
                )}
              </button>

              <form onSubmit={handleSearchSubmit}>
                <label className={`ml-1 mb-2 block text-xs font-bold ${theme.subText}`}>{student ? "음악 검색" : "SEARCH MODEL"}</label>
                <div className={`flex gap-3 ${isGenerating ? "pointer-events-none" : ""}`}>
                  <div className="relative flex-1">
                    <Search className={`absolute left-4 top-1/2 h-5 w-5 -translate-y-1/2 ${theme.subText}`} />
                    <input
                      type="text"
                      value={query}
                      onChange={(event) => setQuery(event.target.value)}
                      className={`w-full rounded-xl border py-3 pl-12 pr-4 transition-all focus:outline-none focus:ring-2 focus:ring-blue-500/50 ${theme.inputBg} ${theme.text} ${theme.cardBorder}`}
                      placeholder="아티스트, 곡 제목을 입력하세요..."
                      disabled={isRenderingLocked}
                    />
                  </div>
                  <button
                    type="submit"
                    className="rounded-xl bg-blue-600 px-6 font-medium text-white shadow-lg shadow-blue-900/20 transition-colors hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
                    disabled={searchLoading || isRenderingLocked}
                  >
                    {searchLoading ? "검색중" : "검색"}
                  </button>
                </div>
              </form>
              {student && (
                <div className="mt-3 flex flex-wrap gap-2 text-sm">
                  <label className={`inline-flex cursor-pointer items-center gap-2 rounded-xl border px-3 py-2 focus-within:ring-2 focus-within:ring-blue-500 ${theme.cardBorder} ${theme.hoverBg} ${isRenderingLocked ? "opacity-50" : ""}`}>
                    <ImagePlus size={17} /> 내 표지 열기
                    <input type="file" className="sr-only" accept="image/jpeg,image/png,image/webp" disabled={isRenderingLocked}
                      onChange={e => {
                        const file = e.currentTarget.files?.[0];
                        e.currentTarget.value = "";
                        if (file) void handleFile(file);
                      }} />
                  </label>
                  <label className={`inline-flex cursor-pointer items-center gap-2 rounded-xl border px-3 py-2 focus-within:ring-2 focus-within:ring-blue-500 ${theme.cardBorder} ${theme.hoverBg}`}>
                    <Music2 size={17} /> {audio ? "음악 바꾸기" : "내 음악 듣기"}
                    <input type="file" className="sr-only" accept="audio/*"
                      onChange={e => {
                        const file = e.currentTarget.files?.[0];
                        e.currentTarget.value = "";
                        if (file) setAudio({ name: file.name, url: URL.createObjectURL(file) });
                      }} />
                  </label>
                  {examples.length > 0 && !audio && (
                    <button type="button" className="inline-flex items-center gap-2 rounded-xl bg-blue-500/10 px-3 py-2 text-blue-400 hover:bg-blue-500/20"
                      onClick={() => setAudio({ name: "Small Hours · 시연곡", url: "./demo/small-hours.m4a" })}>
                      <Music2 size={17} /> 시연곡 듣기
                    </button>
                  )}
                </div>
              )}
            </section>

            <section
              className={`flex min-h-[300px] flex-1 flex-col rounded-3xl border p-6 transition-all duration-500 ${theme.cardBg} ${theme.cardBorder} ${theme.shadow} ${
                isGenerating ? "pointer-events-none select-none grayscale opacity-40" : ""
              }`}
            >
              <div className="mb-4 flex items-end justify-between">
                <h3 className={`flex items-center gap-2 text-lg font-bold ${theme.text}`}>
                  <ListMusic className="h-5 w-5 text-blue-500" />
                  {showExamples ? "예시로 만들어 보기" : "검색 결과"}
                  <span className="rounded-full bg-blue-500/10 px-2 py-0.5 text-sm text-blue-500">{showExamples ? examples.length : tracks.length}</span>
                </h3>
                {isGenerating && <Lock className={`h-5 w-5 animate-bounce ${theme.subText}`} />}
              </div>

              {showExamples ? (
                <ExampleCovers examples={examples} onSelect={handleExample} disabled={isRenderingLocked} />
              ) : tracks.length === 0 ? (
                <p className={`my-auto text-center text-sm ${theme.subText}`}>검색 결과가 여기에 표시됩니다.</p>
              ) : (
                <div className="space-y-3 overflow-y-auto pr-1">
                  {tracks.map((item) => {
                    const isSelected = selectedTrack?.track_id === item.track_id;
                    return (
                      <button
                        key={item.track_id}
                        type="button"
                        onClick={() => handleSelectTrack(item)}
                        disabled={isRenderingLocked}
                        className={`group flex w-full items-center gap-4 rounded-xl border p-3 text-left transition-all ${theme.hoverBg} ${
                          isSelected ? "border-blue-500/70" : "border-transparent"
                        } ${isRenderingLocked ? "cursor-not-allowed" : "cursor-pointer"}`}
                      >
                        <div className="h-14 w-14 shrink-0 overflow-hidden rounded-lg bg-gradient-to-br from-slate-800 to-black shadow-md">
                          <img src={item.album_art_url} alt={`${item.title} album art`} className="h-full w-full object-cover" loading="lazy" />
                        </div>

                        <div className="min-w-0 flex-1">
                          <MarqueeText
                            text={item.title}
                            className={`font-bold transition-colors group-hover:text-blue-500 ${theme.text}`}
                            containerClassName="max-w-full"
                            pauseOnHover={false}
                          />
                          <MarqueeText
                            text={item.artist}
                            className={`text-sm ${theme.subText}`}
                            containerClassName="max-w-full"
                            pauseOnHover={false}
                          />
                        </div>

                        <div className="min-w-[80px] text-right">
                          <div className="mb-1 font-mono text-xs font-bold text-blue-500">{(item.score * 100).toFixed(1)}%</div>
                          <div className={`h-1 w-full rounded-full ${isDarkMode ? "bg-gray-700" : "bg-gray-200"}`}>
                            <div className="h-full rounded-full bg-blue-500" style={{ width: `${Math.max(0, Math.min(100, item.score * 100))}%` }} />
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </section>

            <section
              className={`flex h-[180px] flex-col rounded-2xl border p-5 transition-all duration-500 ${theme.cardBg} ${theme.cardBorder} ${theme.shadow} ${
                isGenerating ? "pointer-events-none select-none grayscale opacity-40" : ""
              }`}
            >
              <div className="mb-3 flex items-center justify-between">
                <h3 className={`flex items-center gap-2 text-sm font-bold uppercase tracking-wide ${theme.subText}`}>
                  <History className="h-4 w-4" />
                  최근 만든 영상
                </h3>
                <button
                  type="button"
                  onClick={handleClearHistory}
                  className={`rounded-md p-1 transition-colors ${isDarkMode ? "text-gray-400 hover:bg-white/10 hover:text-white" : "text-slate-500 hover:bg-slate-100 hover:text-slate-900"} disabled:cursor-not-allowed disabled:opacity-50`}
                  aria-label="Clear recent history"
                  title="Recent History 삭제"
                  disabled={historyItems.length === 0 || isRenderingLocked}
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
              {historyItems.length === 0 ? (
                <p className={`my-auto text-center text-sm ${theme.subText}`}>아직 생성 기록이 없습니다.</p>
              ) : (
                <div className="flex-1 space-y-2 overflow-y-auto pr-1">
                  {historyItems.map((history) => (
                    <button
                      type="button"
                      key={history.id}
                      onClick={() => void handleSelectHistory(history)}
                      disabled={isRenderingLocked}
                      className={`group flex w-full items-center justify-between rounded-lg p-2 text-left transition-colors ${
                        isDarkMode ? "hover:bg-white/5" : "hover:bg-slate-100"
                      } ${isRenderingLocked ? "cursor-not-allowed" : ""}`}
                    >
                      <div className="flex items-center gap-3 overflow-hidden">
                        <div className={`h-8 w-8 shrink-0 overflow-hidden rounded-md ${isDarkMode ? "bg-gray-700" : "bg-slate-200"}`}>
                          {history.albumArtUrl ? (
                            <img src={history.albumArtUrl} alt={`${history.title} album art`} className="h-full w-full object-cover" loading="lazy" />
                          ) : (
                            <div
                              className={`h-full w-full transition-colors ${
                                isDarkMode ? "bg-gray-700 group-hover:bg-blue-500/20" : "bg-slate-200 group-hover:bg-blue-100"
                              }`}
                            />
                          )}
                        </div>
                        <MarqueeText
                          text={`${history.title} - ${history.artist}`}
                          className={`text-sm ${
                            isDarkMode ? "text-gray-300 group-hover:text-white" : "text-slate-600 group-hover:text-slate-900"
                          }`}
                          containerClassName="max-w-full"
                        />
                      </div>
                      <span className={`whitespace-nowrap font-mono text-xs ${theme.subText}`}>
                        {formatRelativeTime(history.updatedAt)}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </section>

            {error && (
              <section className="rounded-xl border border-red-400/70 bg-red-500/10 px-4 py-3 text-sm text-red-300">
                {error}
              </section>
            )}
          </div>
        </div>
      </div>

      <footer
        className={`fixed inset-x-0 bottom-0 z-50 border-t backdrop-blur-xl transition-colors duration-500 ${theme.playerBg}`}
      >
        <div className="relative mx-auto flex h-24 w-full max-w-[1600px] items-center px-4 sm:px-6 lg:px-8">
          <div className="hidden min-w-0 flex-1 items-center gap-3 lg:flex lg:max-w-[26%]">
            <div className={`h-12 w-12 shrink-0 rounded-md ${isDarkMode ? "bg-gray-800" : "bg-slate-200"}`}>
              {(selectedTrack || featured) && (
                <img
                  src={selectedTrack?.album_art_url ?? featured?.file}
                  alt={`${selectedTrack?.title ?? featured?.title} album art thumbnail`}
                  className="h-full w-full rounded-md object-cover"
                  loading="lazy"
                />
              )}
            </div>
            <div className="min-w-0">
              <MarqueeText text={audio?.name ?? selectedTrack?.title ?? featured?.title ?? "음악을 선택하세요"} className={`text-sm font-bold ${theme.text}`} />
              <MarqueeText text={audio ? "이 브라우저에서 재생" : selectedTrack?.artist ?? featured?.artist ?? "아티스트"} className={`text-xs ${theme.subText}`} />
            </div>
          </div>

          <div className="pointer-events-none absolute inset-x-0 top-1/2 -translate-y-1/2 px-4 sm:px-6 lg:px-8">
            <div className="pointer-events-auto">
              {audio ? (
                <div className="mx-auto flex max-w-md items-center gap-2">
                  <audio controls autoPlay loop key={audio.url} src={audio.url} className="h-11 w-full" aria-label={audio.name}
                    onError={() => setError("이 음악 파일을 재생할 수 없어요.")}/>
                  <button type="button" aria-label="내 음악 닫기" onClick={() => setAudio(null)} className="rounded-full p-2"><X size={18} /></button>
                </div>
              ) : student && !selectedTrack?.youtube_video_id ? (<p className={`mx-auto max-w-sm text-center text-sm ${theme.subText}`}>표지를 만드는 동안에도 음악을 재생할 수 있어요.</p>) : <AudioControlBar selectedTrack={selectedTrack} isDarkMode={isDarkMode} />}
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}
