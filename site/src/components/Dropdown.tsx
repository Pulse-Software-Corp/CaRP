"use client";

import { useId, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import { CaretDown, Check } from "@phosphor-icons/react";
import { ProviderMark } from "@/components/ProviderMark";
import styles from "./Dropdown.module.css";

type Option = { value: string; label: string; provider?: string; detail?: string };
type Props = {
  label: string;
  value: string;
  options: readonly Option[];
  onChange: (value: string) => void;
  className?: string;
  variant?: "plain" | "default";
};

function position(trigger: HTMLButtonElement, list: HTMLUListElement) {
  const rect = trigger.getBoundingClientRect();
  const viewport = window.visualViewport;
  const left = (viewport?.offsetLeft ?? 0) + 8;
  const top = (viewport?.offsetTop ?? 0) + 8;
  const width = (viewport?.width ?? document.documentElement.clientWidth) - 16;
  const height = (viewport?.height ?? document.documentElement.clientHeight) - 16;
  const below = top + height - rect.bottom - 6;
  const above = rect.top - top - 6;
  list.style.minWidth = Math.min(width, Math.max(168, rect.width)) + "px";
  list.style.maxWidth = Math.min(width, Math.max(380, rect.width)) + "px";
  const desired = Math.min(list.scrollHeight, 340);
  const flip = below < desired && above > below;
  list.style.maxHeight = Math.min(340, flip ? above : below) + "px";
  list.style.left = Math.max(left, Math.min(rect.left, left + width - list.offsetWidth)) + "px";
  list.style.top = (flip ? rect.top - 6 - list.offsetHeight : rect.bottom + 6) + "px";
}

export function Dropdown({ label, value, options, onChange, className = "", variant = "default" }: Props) {
  const id = useId();
  const trigger = useRef<HTMLButtonElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const search = useRef({ text: "", time: 0 });
  const [highlight, setHighlight] = useState<number | null>(null);
  const selected = options.findIndex((item) => item.value === value);
  const current = options[selected];
  const open = highlight !== null && options.length > 0;
  const last = options.length - 1;
  const active = Math.min(last, Math.max(0, highlight ?? selected));

  function close() {
    search.current.text = "";
    setHighlight(null);
  }

  function choose(index: number) {
    close();
    if (index !== selected) onChange(options[index].value);
  }

  useLayoutEffect(() => {
    const button = trigger.current;
    const menu = list.current;
    if (!open || !button || !menu) return;

    function outside(event: Event) {
      const path = event.composedPath();
      if (!path.includes(button!) && !path.includes(menu!)) close();
    }
    const update = () => position(button, menu);
    update();
    const observer = new ResizeObserver(update);
    observer.observe(button);
    observer.observe(menu);
    document.addEventListener("pointerdown", outside, true);
    document.addEventListener("focusin", outside, true);
    window.addEventListener("blur", close);
    window.addEventListener("scroll", update, true);
    window.addEventListener("resize", update);
    window.visualViewport?.addEventListener("resize", update);
    window.visualViewport?.addEventListener("scroll", update);
    return () => {
      observer.disconnect();
      document.removeEventListener("pointerdown", outside, true);
      document.removeEventListener("focusin", outside, true);
      window.removeEventListener("blur", close);
      window.removeEventListener("scroll", update, true);
      window.removeEventListener("resize", update);
      window.visualViewport?.removeEventListener("resize", update);
      window.visualViewport?.removeEventListener("scroll", update);
    };
  }, [open]);

  useLayoutEffect(() => {
    const menu = list.current;
    const row = menu?.children[active];
    if (!menu || !(row instanceof HTMLElement)) return;
    const bottom = row.offsetTop + row.offsetHeight;
    if (row.offsetTop < menu.scrollTop) menu.scrollTop = row.offsetTop;
    else if (bottom > menu.scrollTop + menu.clientHeight) menu.scrollTop = bottom - menu.clientHeight;
  }, [open, active]);

  function keyDown(event: KeyboardEvent<HTMLButtonElement>) {
    const { key } = event;
    if (event.ctrlKey || event.metaKey || event.nativeEvent.isComposing) return;
    if (key === "Tab") {
      if (open) choose(active);
      return;
    }
    if (key === "Escape" && !open) return;
    if (key.length === 1 && key !== " " && !event.altKey) {
      event.preventDefault();
      const now = performance.now();
      const letter = key.toLowerCase();
      const previous = now - search.current.time < 650 ? search.current.text : "";
      const text = previous === letter ? letter : previous + letter;
      search.current = { text, time: now };
      const start = text.length === 1 ? active + 1 : active;
      for (let step = 0; step < options.length; step++) {
        const index = (start + step) % options.length;
        if (options[index].label.toLowerCase().startsWith(text)) {
          setHighlight(index);
          break;
        }
      }
      return;
    }
    search.current.text = "";
    switch (key) {
      case "ArrowDown":
        setHighlight(open ? Math.min(active + 1, last) : active);
        break;
      case "ArrowUp":
        setHighlight(open ? Math.max(active - 1, 0) : active);
        break;
      case "Home":
        setHighlight(0);
        break;
      case "End":
        setHighlight(last);
        break;
      case "Enter":
      case " ":
        if (open) choose(active);
        else setHighlight(active);
        break;
      case "Escape":
        event.stopPropagation();
        close();
        break;
      default:
        return;
    }
    event.preventDefault();
  }

  return (
    <>
      <button
        ref={trigger}
        type="button"
        role="combobox"
        aria-label={label}
        aria-expanded={open}
        aria-haspopup="listbox"
        aria-controls={open ? id : undefined}
        aria-activedescendant={open ? `${id}-${active}` : undefined}
        disabled={!options.length}
        className={`${styles.trigger} ${variant === "plain" ? styles.plain : "select"} ${className}`}
        onClick={(event) => {
          event.currentTarget.focus({ preventScroll: true });
          if (open) close();
          else setHighlight(active);
        }}
        onKeyDown={keyDown}
      >
        {current?.provider && <ProviderMark id={current.provider} size={variant === "plain" ? 19 : 16} />}
        <span className={styles.value}>{current?.label ?? label}</span>
        <CaretDown size={14} aria-hidden="true" className={styles.caret} />
      </button>
      {open && (
        <ul id={id} ref={list} role="listbox" aria-label={label} className={styles.list}>
          {options.map((option, index) => (
            <li
              id={`${id}-${index}`}
              key={option.value}
              role="option"
              aria-selected={index === selected}
              data-active={index === active}
              onMouseDown={(event) => event.preventDefault()}
              onPointerMove={(event) => {
                if (event.pointerType === "mouse") setHighlight(index);
              }}
              onClick={() => choose(index)}
            >
              {option.provider && <ProviderMark id={option.provider} size={18} />}
              <span className={styles.name}>{option.label}</span>
              {option.detail != null && <span className={styles.detail}>{option.detail}</span>}
              <Check size={15} weight="bold" aria-hidden="true" className={styles.check} />
            </li>
          ))}
        </ul>
      )}
    </>
  );
}
