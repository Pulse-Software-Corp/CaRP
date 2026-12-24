import Image from "next/image";
import Link from "next/link";
import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { api, titleOf, type Summary } from "./records";
import s from "./DocumentLibrary.module.css";

function searchable(text: string) {
  return text
    .toLowerCase()
    .normalize("NFD")
    .replace(/\p{Diacritic}/gu, "")
    .replace(/[’']/g, "");
}

export function DocumentLibrary({ documents }: { documents: Summary[] }) {
  const [saved] = useState(
    () => window.history.state?.carpGallery as { query: string; top: number; id: string } | undefined,
  );
  const [query, setQuery] = useState(saved?.query ?? "");
  const list = useRef<HTMLUListElement>(null);
  useLayoutEffect(() => {
    if (!saved) return;
    const frame = requestAnimationFrame(() => {
      window.scrollTo({ top: saved.top, behavior: "instant" });
      const item = document.getElementById("doc-" + saved.id);
      item?.focus({ preventScroll: true });
      item?.scrollIntoView({ block: "nearest", behavior: "instant" });
    });
    return () => cancelAnimationFrame(frame);
  }, [saved]);
  const collection = useMemo(() => {
    const items = documents.map((doc) => {
      const title = titleOf(doc);
      const source = doc.source;
      const search = searchable([title, source, doc.id, doc.filename].join(" "));
      return { doc, title, source, search };
    });
    return items.sort((a, b) => a.title.localeCompare(b.title));
  }, [documents]);
  const terms = searchable(query.trim()).split(/\s+/);
  const visible = collection.filter((item) => terms.every((term) => item.search.includes(term)));
  return (
    <section className={s.gallery} aria-label="Document library">
      <div className={s.heading}>
        <h1>
          Documents <sup aria-live="polite">{visible.length}</sup>
        </h1>
        <label className={s.search}>
          <svg
            width="19"
            height="19"
            viewBox="0 0 20 20"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.5"
            aria-hidden="true"
          >
            <circle cx="8.6" cy="8.6" r="6.25" />
            <path d="M13.2 13.2 18 18" />
          </svg>
          <input
            type="search"
            placeholder="Search by title or source"
            aria-label="Search by title or source"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.nativeEvent.isComposing) list.current?.querySelector("a")?.click();
            }}
          />
        </label>
      </div>
      {visible.length ? (
        <ul ref={list} className={s.grid}>
          {visible.map(({ doc, title, source }) => (
            <li key={doc.id}>
              <Link
                id={"doc-" + doc.id}
                href={"/documents?doc=" + doc.id}
                prefetch={false}
                onNavigate={() =>
                  window.history.replaceState(
                    {
                      ...window.history.state,
                      carpGallery: { query, top: window.scrollY, id: doc.id },
                    },
                    "",
                  )
                }
                className={s.item}
                title={title + " · " + doc.id}
              >
                <span className={s.preview}>
                  <Image alt="" src={api + "/thumb/" + doc.id + ".webp"} width={400} height={480} unoptimized />
                </span>
                <strong dir="auto">{title}</strong>
                <span className={s.meta}>
                  <span>{source === "The Metropolitan Museum of Art" ? "The Met" : source}</span>
                  <span>
                    {doc.pages} {doc.pages === 1 ? "page" : "pages"}
                  </span>
                </span>
              </Link>
            </li>
          ))}
        </ul>
      ) : (
        <p className={s.empty}>
          No documents match your search. <button onClick={() => setQuery("")}>Clear search</button>
        </p>
      )}
    </section>
  );
}
