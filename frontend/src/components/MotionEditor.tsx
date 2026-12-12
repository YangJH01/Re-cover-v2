import { PointerEvent, useEffect, useRef, useState } from "react";
import { Brush, LockKeyhole, MousePointerClick, RotateCcw, Sparkles, Undo2, X } from "lucide-react";

import { previewSelection, suggestPositions, type BrushLine, type BrushPoint, type MotionGuide } from "../api";

type Props = {
  file: File;
  initial?: MotionGuide;
  selectionJob?: string;
  onClose: () => void;
  onApply: (guide?: MotionGuide) => void;
};

const effects = [
  ["auto", "자동 유지"], ["float", "물체 이동"], ["wind", "바람"], ["water", "물결"], ["air", "안개"],
  ["body", "흔들림"], ["flow", "물감"], ["light", "빛"], ["orbit", "빛 회전"], ["spin", "원판 회전"]
] as const;
const moves = ["오른쪽", "아래", "왼쪽", "위"];
const toggle = "rounded-lg border px-2 py-2 text-sm font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-blue-400";
const regular = "border-slate-700 text-slate-300 hover:bg-slate-800";

export function MotionEditor({ file, initial, selectionJob, onClose, onApply }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [url, setUrl] = useState("");
  const [size, setSize] = useState([1000, 1000]);
  const [action, setAction] = useState<MotionGuide["action"]>(initial?.action ?? "wind");
  const [mode, setMode] = useState<BrushLine[0]>(
    initial?.action === "auto" ? "hold" : selectionJob && initial?.strokes.some(s => s[0] === "pick") ? "pick" : "move"
  );
  const [amount, setAmount] = useState(initial?.amount ?? 100);
  const [angle, setAngle] = useState(initial?.angle ?? 0);
  const [radius, setRadius] = useState(85);
  const spin = action === "spin";
  const drawingDisk = spin && mode === "move";
  const brushes = useState<BrushLine[]>(initial?.action === "spin" ? [] : initial?.strokes ?? []);
  const disks = useState<BrushLine[]>(initial?.action === "spin" ? initial.strokes : []);
  const [strokes, setStrokes] = spin ? disks : brushes;
  const [turn, setTurn] = useState(initial?.action === "spin" ? initial.amount : 100);
  const [reverse, setReverse] = useState(initial?.action === "spin" && initial.angle >= 180);
  const [cursor, setCursor] = useState<BrushPoint | null>(null);
  const [show, setShow] = useState(true);
  const drag = useRef<number | null>(null);
  const [w, h] = size;
  const directed = !spin && !["auto", "float", "water", "orbit"].includes(action);
  const auto = action === "auto";
  const [positions, setPositions] = useState<Awaited<ReturnType<typeof suggestPositions>>>({});
  const recommended = positions[action];
  const canPick = !!selectionJob && !auto && !spin && action !== "float";
  const active = strokes.filter(([kind]) => auto ? kind === "hold" : canPick || kind !== "pick");
  const picks = active.filter(s => s[0] === "pick").length;
  const full = strokes.length >= 32 || strokes.reduce((n, s) => n + s[2].length, 0) >= 384;
  const canRender = auto || active.some(s => s[0] !== "hold");
  const [overlay, setOverlay] = useState("");
  const [previewFailed, setPreviewFailed] = useState(false);

  useEffect(() => {
    if (!selectionJob) return;
    const controller = new AbortController();
    suggestPositions(selectionJob, controller.signal).then(data => {
      if (!controller.signal.aborted) setPositions(data);
    }).catch(() => {
      if (!controller.signal.aborted) setPositions({});
    });
    return () => controller.abort();
  }, [selectionJob]);

  useEffect(() => {
    setOverlay("");
    setPreviewFailed(false);
    if (!selectionJob || !picks) return;
    // Direction and strength change playback, not which locations match the click.
    const controller = new AbortController();
    let url: string | undefined;
    const timer = window.setTimeout(async () => {
      try {
        const mask = await previewSelection(selectionJob, { action, strokes, amount: 100, angle: 0 }, controller.signal);
        if (controller.signal.aborted) return;
        url = URL.createObjectURL(mask);
        setOverlay(url);
      } catch {
        if (!controller.signal.aborted) setPreviewFailed(true);
      }
    }, 100);
    return () => {
      clearTimeout(timer);
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [selectionJob, picks, action, strokes]);

  useEffect(() => {
    const element = dialog.current!;
    const src = URL.createObjectURL(file);
    setUrl(src);
    element.showModal();
    return () => {
      element.close();
      URL.revokeObjectURL(src);
    };
  }, [file]);

  // Radius uses the shorter side. Keep each disk inside the cover and
  // separate from the others so its center stays under the pointer.
  const diskRadius = ([x, y]: BrushPoint, r: number, lines: BrushLine[]) => {
    let limit = Math.min(w * Math.min(x, 1000-x), h * Math.min(y, 1000-y)) / 1000;
    for (const [layer, other, [[u, v]]] of lines) {
      if (layer === "move") limit = Math.min(limit, Math.hypot((x-u)*w, (y-v)*h) / 1000 - other - 6);
    }
    return Math.floor(Math.min(500, Math.max(5, r), limit));
  };

  const addPick = (xy: BrushPoint) => {
    if (!canPick || full || picks >= 8) return;
    setStrokes(lines => [...lines, ["pick", 15, [xy]]]);
  };

  const draw = (e: PointerEvent<SVGSVGElement>, down: boolean) => {
    const box = e.currentTarget.getBoundingClientRect();
    const clamp = (n: number) => Math.min(1000, Math.max(0, Math.round(n * 1000)));
    const xy: BrushPoint = [clamp((e.clientX - box.left) / box.width), clamp((e.clientY - box.top) / box.height)];
    setCursor(xy);
    if ((down && full) || !e.isPrimary || !show) return;
    if (down) {
      if (e.button !== 0 || drag.current !== null) return;
      if (mode === "pick") {
        addPick(xy);
        return;
      }
      const initialRadius = drawingDisk ? diskRadius(xy, radius, strokes) : radius;
      if (initialRadius < 5) return;
      e.currentTarget.setPointerCapture(e.pointerId);
      drag.current = e.pointerId;
      setStrokes(lines => [...lines, [mode, initialRadius, [xy]]]);
    } else if (drag.current === e.pointerId) {
      setStrokes(lines => {
        const line = lines[lines.length - 1];
        if (!line) return lines;
        const [kind, r, path] = line;
        const [x, y] = path[path.length - 1];
        const distance = Math.hypot((x - xy[0]) * w, (y - xy[1]) * h) / 1000;
        if (spin && kind === "move") {
          const others = lines.slice(0, -1);
          return [...others, [kind, diskRadius([x, y], distance, others), path]];
        }
        if (distance < Math.max(7, r * 0.25) || lines.reduce((n, s) => n + s[2].length, 0) >= 384) return lines;
        return [...lines.slice(0, -1), [kind, r, [...path, xy]]];
      });
    }
  };

  const undo = () => {
    drag.current = null;
    const last = strokes.lastIndexOf(active[active.length - 1]);
    if (last >= 0) setStrokes(strokes.filter((_, i) => i !== last));
  };

  return (
    <dialog ref={dialog} className="m-auto max-h-[95dvh] w-[min(960px,96vw)] overflow-auto rounded-3xl border border-slate-700 bg-slate-950 p-4 text-white shadow-2xl backdrop:bg-black/75 sm:p-6"
      aria-labelledby="edit-title" onCancel={onClose}
      onKeyDown={e => { if ((e.ctrlKey || e.metaKey) && e.key === "z") {e.preventDefault(); undo();} }}>
      <header className="mb-4 flex items-center justify-between gap-3">
        <div>
          <h2 id="edit-title" className="text-lg font-bold sm:text-xl">움직임 지정</h2>
          <p className="mt-1 text-xs text-slate-400 [word-break:keep-all]">음악을 들으며 바꿔 보세요. 이전 버전은 기록에 남아요.</p>
        </div>
        <button type="button" aria-label="편집 닫기" onClick={onClose} className="rounded-full bg-slate-800 p-2"><X size={19}/></button>
      </header>
      <div className="grid items-start gap-4 md:grid-cols-[minmax(0,1fr)_320px] md:gap-6">
        <div>
          <div className="flex min-h-32 items-center justify-center overflow-hidden rounded-2xl bg-black">
            <div className="relative inline-grid max-w-full">
              <img src={url || undefined} alt="영역을 지정할 원본 표지" draggable={false}
                className="block max-h-[40dvh] w-auto max-w-full select-none md:max-h-[62dvh]"
                onLoad={e => {
                  const { naturalWidth: x, naturalHeight: y } = e.currentTarget;
                  const unit = 1000 / Math.min(x, y);
                  setSize([x * unit, y * unit]);
                }} />
              {show && overlay && <img alt="모델이 찾은 예상 움직임 범위" draggable={false}
                src={overlay} className="pointer-events-none absolute inset-0 h-full w-full select-none" />}
              <svg role="img" aria-label="표지에 영역 그리기" viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none"
                className="absolute inset-0 h-full w-full touch-none select-none" style={{ cursor: show ? "crosshair" : "default" }}
                onPointerDown={e => draw(e, true)} onPointerMove={e => draw(e, false)}
                onPointerLeave={() => setCursor(null)} onLostPointerCapture={() => {drag.current = null;}}>
                {show && (["move", "hold"] as const).map(kind => (
                  <g key={kind} opacity={spin && kind === "move" ? .22 : .5} stroke={kind === "move" ? "#26e6cd" : "#ff7569"} fill="none" strokeLinecap="round" strokeLinejoin="round">
                    {active.map(([layer, r, points], i) => layer === kind && (
                      points.length === 1
                        ? <circle key={i} cx={points[0][0] * w / 1000} cy={points[0][1] * h / 1000} r={r} fill={kind === "move" ? "#26e6cd" : "#ff7569"} stroke="none"/>
                        : <polyline key={i} strokeWidth={2*r} points={points.map(([x,y]) => `${x*w/1000},${y*h/1000}`).join(" ")} />
                    ))}
                  </g>
                ))}
                {show && active.map(([layer, , [[x,y]]], i) => layer === "pick" && (
                  <g key={i} transform={`translate(${x*w/1000},${y*h/1000})`}>
                    <circle r={18} fill="#071322" stroke="white" strokeWidth={4}/>
                    <circle r={8} fill="#26e6cd"/>
                  </g>
                ))}
                {show && spin && active.map(([layer, r, [[x,y]]], i) => layer === "move" && (
                  <g key={i} transform={`translate(${x*w/1000},${y*h/1000})`} style={{filter:"drop-shadow(0 1px 2px black)"}}>
                    <circle r={r} fill="none" stroke="#5efae2" strokeWidth={4}/>
                    <circle r={6} fill="white"/>
                  </g>
                ))}
                {cursor && show && <circle cx={cursor[0]*w/1000} cy={cursor[1]*h/1000} r={drawingDisk || mode === "pick" ? 9 : radius}
                  fill="none" stroke="white" strokeWidth={3} style={{filter:"drop-shadow(0 1px 1px black)"}} />}
              </svg>
            </div>
          </div>
          <div className="mt-3 flex flex-wrap items-center justify-between gap-1 text-xs font-medium text-slate-300">
            <label className="flex items-center gap-2"><input type="checkbox" checked={show} onChange={e => setShow(e.target.checked)}/>영역 표시</label>
            {canPick && recommended && !picks && <button type="button" disabled={full}
              className="inline-flex items-center gap-1 rounded-lg bg-teal-300/10 px-2 py-2 font-semibold text-teal-200 hover:bg-teal-300/20 disabled:opacity-40"
              onClick={() => {
                setMode("pick");
                setShow(true);
                addPick(recommended);
              }}><Sparkles size={14}/>위치 추천</button>}
            <button type="button" disabled={!active.length} onClick={undo} className="inline-flex items-center gap-1 p-2 disabled:opacity-40"><Undo2 size={15}/>되돌리기</button>
            <button type="button" disabled={!strokes.length} onClick={() => setStrokes([])} className="p-2 disabled:opacity-40">모두 지우기</button>
          </div>
        </div>
        <div className="space-y-4">
          <div className="grid grid-cols-3 gap-1.5" aria-label="효과">
            {effects.map(([value, label]) => <button type="button" key={value} aria-pressed={action===value}
              className={`${toggle} !px-0.5 !text-[13px] ${value==="auto"?"col-span-3":""} ${action===value ? "border-blue-400 bg-blue-500/25 text-white" : regular}`}
              onClick={() => {
                setAction(value);
                setMode(value === "auto" ? "hold" : mode === "pick" && value !== "spin" && value !== "float" ? "pick" : "move");
                setShow(true);
              }}>{label}</button>)}
          </div>
          <div className={`grid gap-1.5 ${canPick ? "grid-cols-3" : "grid-cols-2"}`}>
            {canPick && <button type="button" aria-pressed={mode==="pick"}
              className={`${toggle} flex items-center justify-center gap-1 !px-1 ${mode==="pick"?"border-teal-400 bg-teal-500/15 text-teal-200":regular}`}
              onClick={()=>{setMode("pick");setShow(true);}}><MousePointerClick size={16}/>AI 선택</button>}
            <button type="button" disabled={auto} aria-pressed={mode==="move"}
              className={`${toggle} flex items-center justify-center gap-2 disabled:opacity-30 ${mode==="move"?"border-teal-400 bg-teal-500/15 text-teal-200":regular}`}
              onClick={()=>{setMode("move");setShow(true);}}><Brush size={16}/>움직이기</button>
            <button type="button" aria-pressed={mode==="hold"}
              className={`${toggle} flex items-center justify-center gap-2 ${mode==="hold"?"border-rose-400 bg-rose-500/15 text-rose-200":regular}`}
              onClick={()=>{setMode("hold");setShow(true);}}><LockKeyhole size={16}/>고정하기</button>
          </div>
          <p className="min-h-10 text-[13px] [word-break:keep-all] leading-5 text-slate-300" aria-live="polite">
            {full ? "표시가 가득 찼어요. 일부를 되돌리거나 지워 주세요." : !show ? "영역 표시를 켜면 다시 그릴 수 있어요." :
              picks > 0 && previewFailed ? "예상 범위를 불러오지 못했어요. 점을 되돌리고 직접 칠할 수도 있어요." :
              picks > 0 && !overlay ? "같이 움직일 곳을 찾고 있어요…" :
              mode === "pick" && !picks ? recommended ? "움직일 곳을 한 번 짚거나 ‘위치 추천’을 눌러 보세요." : "표지에서 움직일 곳을 한 번 짚어 주세요. 모델이 함께 움직일 곳을 찾아요." :
              picks > 0 ? `선택 ${picks}/8 · 민트색이 예상 범위예요. 점을 되돌리거나 붓으로 더하고, 멈출 곳은 빨간색으로 고정하세요.` :
              auto ? "자동 동작을 유지하며 빨간 곳만 고정해요. 기존에 칠한 민트색은 적용되지 않아요." :
              drawingDisk ? "원판 중심을 누르고 가장자리까지 당기세요. 떨어진 원은 각자 회전해요. 원 안쪽 글자는 고정하기로 칠하세요." :
              action === "float" ? "물체 안쪽을 칠하면 주변에서 경계를 찾아 통째로 움직여요. 분리가 어려우면 칠한 곳만 흔들려요." :
              "민트색으로 칠한 곳에 효과를 줘요. 겹친 곳은 빨간색으로 고정되니 경계를 먼저 확인하세요."}
          </p>
          {!drawingDisk && mode !== "pick" && <label className="block text-sm">붓 크기 <span className="float-right tabular-nums text-slate-400">{Math.round(radius/5)}%</span>
            <input aria-label="붓 크기" type="range" min="10" max="300" step="5" className="mt-2 block w-full" value={radius} onChange={e=>setRadius(+e.target.value)}/>
          </label>}
          {spin ? <>
            <div className="grid grid-cols-3 gap-1.5" aria-label="회전량">
              {(["왕복 15°", "한 바퀴", "두 바퀴"]).map((label, i) =>
                <button type="button" key={label} aria-pressed={turn===50*(i+1)} onClick={()=>setTurn(50*(i+1))}
                  className={`${toggle} ${turn===50*(i+1)?"border-blue-400 bg-blue-500/25":regular}`}>{label}</button>)}
            </div>
            <div className="grid grid-cols-2 gap-2" aria-label="회전 방향">
              {["시계 방향", "반시계 방향"].map((label, i) =>
                <button type="button" key={label} aria-pressed={reverse===!!i} onClick={()=>setReverse(!!i)}
                  className={`${toggle} ${reverse===!!i?"border-blue-400 bg-blue-500/25":regular}`}>{label}</button>)}
            </div>
          </> : <label className="block text-sm">효과 강도 <span className="float-right tabular-nums text-slate-400">{amount}%</span>
            <input aria-label="효과 강도" type="range" min="25" max="175" step="5" className="mt-2 block w-full" value={amount} onChange={e=>setAmount(+e.target.value)}/>
          </label>}
          {directed && <div className="flex items-center justify-between gap-2 text-sm">
            <span className="mr-auto">{action==="body"||action==="wind"?"흔들림 축":"진행 방향"}</span>
            {moves.map((label,i)=><button type="button" aria-label={label} aria-pressed={angle===i*90} key={label}
              onClick={()=>setAngle(i*90)} className={`${toggle} w-10 ${angle===i*90?"border-blue-400 bg-blue-500/25":regular}`}>{"→↓←↑"[i]}</button>)}
          </div>}
          <div className="sticky -bottom-4 z-10 space-y-1 border-t border-slate-800 bg-slate-950 pb-2 pt-2 md:static">
            <button type="button" disabled={!canRender}
              onClick={() => onApply(auto && amount===100 && !active.length ? undefined : {
                action, amount: spin ? turn : amount, strokes: active,
                angle: spin ? (reverse ? 180 : 0) : directed ? angle : 0,
              })}
              className="w-full rounded-xl bg-blue-600 py-3 text-sm font-bold text-white transition hover:bg-blue-500 disabled:bg-slate-800 disabled:text-slate-400">
              {canRender ? "이 설정으로 만들기" : spin ? "원판의 중심과 크기를 지정해 주세요" : mode==="pick" ? "움직일 곳을 짚어 주세요" : "움직일 곳을 먼저 칠해 주세요"}
            </button>
            <button type="button" onClick={()=>onApply()} className="flex w-full items-center justify-center gap-1.5 py-2 text-sm text-slate-300"><RotateCcw size={15}/>자동 결과로 돌아가기</button>
          </div>
        </div>
      </div>
    </dialog>
  );
}
