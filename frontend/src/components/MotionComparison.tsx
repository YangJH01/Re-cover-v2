import { RefObject, useEffect, useRef, useState } from "react";
import { ChevronsLeftRight } from "lucide-react";

interface Props {
  reference: RefObject<HTMLVideoElement>;
  image: string;
  automatic?: string;
  edited: boolean;
}

export function MotionComparison({ reference, image, automatic, edited }: Props) {
  const left = useRef<HTMLVideoElement>(null);
  const [position, setPosition] = useState(50);

  useEffect(() => {
    const main = reference.current;
    const other = left.current;
    if (!main || !other) return;
    // Both clips loop over the same six seconds. Follow pause and seek too.
    const sync = () => {
      if (other.readyState < 1) return;
      if (!other.seeking && Math.abs(main.currentTime - other.currentTime) > (main.paused ? 0.015 : 0.055)) {
        other.currentTime = main.currentTime;
      }
      if (main.paused) other.pause();
      else if (other.paused) void other.play().catch(() => {});
    };
    const events = ["playing", "pause", "seeked", "timeupdate"];
    events.forEach(name => main.addEventListener(name, sync));
    other.addEventListener("loadedmetadata", sync);
    sync();
    return () => {
      events.forEach(name => main.removeEventListener(name, sync));
      other.removeEventListener("loadedmetadata", sync);
    };
  }, [reference, automatic]);

  const badge = "absolute top-3 rounded-md bg-black/75 px-2 py-1 text-xs font-semibold text-white";
  return (
    <div className="absolute inset-0 select-none text-white focus-within:ring-2 focus-within:ring-inset focus-within:ring-blue-400">
      <div className="absolute inset-0 bg-black" style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}>
        {automatic ? (
          <video ref={left} muted playsInline loop aria-label="처음 자동으로 만든 영상" src={automatic}
            className="h-full w-full object-contain" />
        ) : (
          <img src={image} alt="비교할 원본 표지" draggable={false} className="h-full w-full object-contain" />
        )}
      </div>
      {position > 16 && <span className={`${badge} left-3`}>{automatic ? "자동" : "원본"}</span>}
      {position < 79 && <span className={`${badge} right-3`}>{edited ? "직접 지정" : "자동"}</span>}
      <div className="absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white shadow-[0_0_5px_#0009]"
        style={{ left: position + "%" }}>
        <span className="absolute left-1/2 top-1/2 flex h-10 w-10 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-white bg-slate-950/80 shadow-lg">
          <ChevronsLeftRight size={22} />
        </span>
      </div>
      <input type="range" min={0} max={100} value={position} aria-label="비교 경계 위치"
        onChange={e => setPosition(Number(e.target.value))}
        className="absolute inset-0 h-full w-full cursor-ew-resize touch-pan-y opacity-0"
      />
    </div>
  );
}
