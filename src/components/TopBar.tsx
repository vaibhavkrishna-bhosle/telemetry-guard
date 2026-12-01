"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { useConsole } from "./console/ConsoleProvider";

const PAGES = [
  { href: "/", name: "Mission control" },
  { href: "/timelapse", name: "Time-lapse" },
  { href: "/stream", name: "Live stream" },
  { href: "/playground", name: "Playground" },
  { href: "/guide", name: "How it works" },
];

function Nav({ current }: { current: string | null }) {
  return (
    <nav aria-label="Main" className="order-last -mx-1 flex w-full gap-1 overflow-x-auto [scrollbar-width:none] lg:order-none lg:w-auto">
      {PAGES.map((p) => (
        <Link
          key={p.href}
          href={p.href}
          aria-current={current === p.href ? "page" : undefined}
          className="whitespace-nowrap border-b-2 border-transparent px-3 py-2 text-sm text-mist transition-colors hover:text-ice aria-[current=page]:border-beam aria-[current=page]:text-ice"
        >
          {p.name}
        </Link>
      ))}
    </nav>
  );
}

function ActiveNav() {
  return <Nav current={usePathname()} />;
}

function Clock() {
  const [now, setNow] = useState("");
  useEffect(() => {
    const tick = () => setNow(new Date().toISOString().replace("T", " ").slice(0, 19));
    tick();
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, []);
  return (
    <span className="text-xs text-mist" suppressHydrationWarning>
      {now ? `UTC ${now}` : ""}
    </span>
  );
}

export function TopBar() {
  const { online } = useConsole();
  return (
    <header className="sticky top-0 z-30 border-b border-edge/60 bg-space/85 backdrop-blur">
      <div className="mx-auto flex max-w-[100rem] flex-wrap items-center gap-x-6 px-4 py-2">
        <Link href="/" className="flex items-center gap-2 py-1">
          <svg viewBox="0 0 32 32" className="size-7" aria-hidden>
            <circle cx="16" cy="16" r="7.5" fill="none" stroke="#e8f2ff" strokeWidth="2.4" />
            <ellipse cx="16" cy="16" rx="15" ry="5.5" transform="rotate(-28 16 16)" fill="none" stroke="#3aa0ff" strokeWidth="2" />
          </svg>
          <span className="font-display text-lg font-semibold">telemetry-guard</span>
        </Link>
        <Suspense fallback={<Nav current={null} />}>
          <ActiveNav />
        </Suspense>
        <div className="ml-auto flex items-center gap-4">
          <span
            role="status"
            className="chip"
            style={{ color: online === null ? "#8ba5c9" : online ? "#2ee6a0" : "#ff4d6a" }}
          >
            {online === null ? "Checking API" : online ? "API online" : "API offline"}
          </span>
          <span className="hidden sm:block">
            <Clock />
          </span>
        </div>
      </div>
    </header>
  );
}
