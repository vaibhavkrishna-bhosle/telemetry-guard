/** Banner scene: Earth's limb at night with a satellite and a ground dish. Decoration only. */
export function Hero() {
  // Fixed star field, so server and browser render the same markup.
  const stars = Array.from({ length: 90 }, (_, i) => ({
    x: (i * 137.5) % 1200,
    y: (i * 61.8) % 150,
    r: i % 11 === 0 ? 1.4 : 0.7,
    o: 0.25 + ((i * 7) % 10) / 14,
  }));
  return (
    <section className="relative overflow-hidden rounded-2xl border border-edge/70">
      <svg viewBox="0 40 1200 130" preserveAspectRatio="xMidYMid slice" className="absolute inset-0 size-full" aria-hidden>
        <defs>
          <linearGradient id="hero-sky" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#030817" />
            <stop offset="1" stopColor="#0a1d44" />
          </linearGradient>
          <radialGradient id="hero-earth" cx="0.62" cy="0" r="0.9">
            <stop offset="0" stopColor="#1f6fd6" />
            <stop offset="0.12" stopColor="#0d3a80" />
            <stop offset="0.45" stopColor="#051330" />
          </radialGradient>
          <radialGradient id="hero-sun">
            <stop offset="0" stopColor="#ffffff" />
            <stop offset="0.2" stopColor="#9fd2ff" stopOpacity="0.9" />
            <stop offset="1" stopColor="#3aa0ff" stopOpacity="0" />
          </radialGradient>
          <filter id="hero-blur" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="6" />
          </filter>
        </defs>
        <rect width="1200" height="220" fill="url(#hero-sky)" />
        {stars.map((s, i) => (
          <circle key={i} cx={s.x} cy={s.y} r={s.r} fill="#cfe5ff" fillOpacity={s.o} />
        ))}
        <path d="M-40 232 Q 640 40 1240 150 L 1240 240 L -40 240 Z" fill="url(#hero-earth)" />
        <path d="M-40 232 Q 640 40 1240 150" fill="none" stroke="#3aa0ff" strokeWidth="9" filter="url(#hero-blur)" />
        <path d="M-40 232 Q 640 40 1240 150" fill="none" stroke="#bfe2ff" strokeWidth="1.4" strokeOpacity="0.85" />
        {Array.from({ length: 70 }, (_, i) => (
          <circle key={i} cx={360 + ((i * 97) % 760)} cy={168 + ((i * 53) % 52)} r="0.9" fill="#ffd9a0" fillOpacity={0.25 + (i % 5) / 9} />
        ))}
        <circle cx="620" cy="128" r="40" fill="url(#hero-sun)" />

        {/* satellite */}
        <g transform="translate(985 94) rotate(-14) scale(0.82)">
          {[-118, 34].map((x) => (
            <g key={x}>
              <rect x={x} y="-17" width="84" height="34" rx="2" fill="#12336b" stroke="#6bb8ff" strokeWidth="1" />
              {[1, 2, 3, 4, 5].map((i) => (
                <line key={i} x1={x + i * 14} y1="-17" x2={x + i * 14} y2="17" stroke="#6bb8ff" strokeOpacity="0.55" />
              ))}
              <line x1={x} y1="0" x2={x + 84} y2="0" stroke="#6bb8ff" strokeOpacity="0.55" />
            </g>
          ))}
          <line x1="-34" y1="0" x2="34" y2="0" stroke="#9db8d8" strokeWidth="3" />
          <rect x="-19" y="-22" width="38" height="44" rx="6" fill="#8fa6c4" />
          <rect x="-19" y="-22" width="19" height="44" rx="6" fill="#c9d8ea" />
          <circle cx="0" cy="31" r="10" fill="#dbe8f7" />
          <circle cx="0" cy="31" r="3" fill="#1c3d6e" />
        </g>

        {/* ground dish with signal arcs */}
        <g transform="translate(1140 142) scale(0.72)">
          <path d="M-8 24 L0 -6 L8 24 Z" fill="#24456f" />
          <ellipse cx="-8" cy="-16" rx="13" ry="27" transform="rotate(48 -8 -16)" fill="#4d7099" stroke="#a8ccf0" />
          <line x1="-8" y1="-16" x2="-34" y2="-40" stroke="#a8ccf0" strokeWidth="1.5" />
          {[14, 26, 38].map((r) => (
            <path key={r} d={`M ${-34 - r} -40 A ${r} ${r} 0 0 1 -34 ${-40 - r}`} fill="none" stroke="#5ab4ff" strokeOpacity={0.9 - r / 60} strokeWidth="1.5" />
          ))}
        </g>
      </svg>
      <div className="relative flex min-h-[7.5rem] flex-col justify-center bg-gradient-to-r from-space/80 via-space/25 to-transparent px-6 py-4 sm:px-8">
        <h1 className="text-3xl font-semibold sm:text-4xl">telemetry-guard</h1>
        <p className="mt-1 max-w-md text-sm leading-relaxed text-ice/85">
          Tells an equipment fault from a cyber attack in satellite telemetry, and shows the evidence behind each verdict.
        </p>
      </div>
    </section>
  );
}
