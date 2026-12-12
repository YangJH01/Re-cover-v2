import { Play } from "lucide-react";

export interface CoverExample {
  title: string;
  artist: string;
  file: string;
  source: string;
  license: string;
  terms: string;
}

export function Credit({ cover }: { cover: CoverExample }) {
  return (
    <span className="flex min-w-0 items-baseline gap-1 text-xs">
      <a className="min-w-0 truncate hover:underline" href={cover.source} target="_blank" rel="noreferrer" title={cover.artist}>
        {cover.artist}
      </a>
      <a className="shrink-0 opacity-80 hover:underline" href={cover.terms} target="_blank" rel="noreferrer">
        {cover.license}
      </a>
    </span>
  );
}

interface Props {
  examples: CoverExample[];
  onSelect: (example: CoverExample) => void;
  disabled: boolean;
}

export function ExampleCovers({ examples, onSelect, disabled }: Props) {
  return (
    <>
      <div className="grid grid-cols-2 gap-x-4 gap-y-5 sm:grid-cols-3">
        {examples.map(cover => (
          <div key={cover.file} className="min-w-0">
            <button type="button" disabled={disabled} onClick={() => onSelect(cover)}
              aria-label={cover.title + " 영상 만들기"}
              className="group block w-full rounded-xl text-left focus-visible:outline-offset-4">
              <div className="relative aspect-square overflow-hidden rounded-xl bg-black/20">
                <img src={cover.file} loading="lazy" alt="" className="h-full w-full object-contain" />
                <span className="absolute inset-x-2 bottom-2 flex items-center justify-center gap-1.5 rounded-lg bg-black/80 px-2 py-1.5 text-xs text-white opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100">
                  <Play size={13} /> 영상 만들기
                </span>
              </div>
              <span className="mt-2 block truncate text-sm font-semibold">{cover.title}</span>
            </button>
            <Credit cover={cover} />
          </div>
        ))}
      </div>
      <p className="mt-4 text-xs leading-relaxed opacity-75">
        표지를 누르면 이 PC에서 새로 만듭니다. 아래의 제작자 이름에서 원본을 확인할 수 있습니다.
        크기를 조절하고 움직임과 빛을 더한 영상에도 각 원작에 표시된 이용 조건을 적용합니다.
      </p>
    </>
  );
}
