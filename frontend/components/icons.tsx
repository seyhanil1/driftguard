import type { SVGProps } from "react";

type P = SVGProps<SVGSVGElement>;
const base = (p: P) => ({
  width: 16,
  height: 16,
  viewBox: "0 0 16 16",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.6,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true,
  ...p,
});

export const CheckCircle = (p: P) => (
  <svg {...base(p)}>
    <circle cx="8" cy="8" r="6.2" />
    <path d="m5.3 8.2 1.9 1.9 3.5-3.9" />
  </svg>
);
export const AlertTriangle = (p: P) => (
  <svg {...base(p)}>
    <path d="M8 2.2 14.4 13H1.6L8 2.2Z" />
    <path d="M8 6.4v3.2M8 11.4v.1" />
  </svg>
);
export const AlertOctagon = (p: P) => (
  <svg {...base(p)}>
    <path d="M5.2 1.8h5.6l3.4 3.4v5.6l-3.4 3.4H5.2L1.8 10.8V5.2l3.4-3.4Z" />
    <path d="M8 5v3.4M8 10.6v.1" />
  </svg>
);
export const MinusCircle = (p: P) => (
  <svg {...base(p)}>
    <circle cx="8" cy="8" r="6.2" />
    <path d="M5.4 8h5.2" />
  </svg>
);
export const Refresh = (p: P) => (
  <svg {...base(p)}>
    <path d="M13.4 8A5.4 5.4 0 1 1 11.8 4.2" />
    <path d="M13.6 2.2v3h-3" />
  </svg>
);
export const Play = (p: P) => (
  <svg {...base(p)}>
    <path d="M4.6 3v10l8-5-8-5Z" />
  </svg>
);
export const Shield = (p: P) => (
  <svg {...base(p)}>
    <path d="M8 1.8 13.4 4v4c0 3-2.3 5.2-5.4 6.2C4.9 13.2 2.6 11 2.6 8V4L8 1.8Z" />
    <path d="m5.8 8 1.6 1.6 2.8-3" />
  </svg>
);
export const Bell = (p: P) => (
  <svg {...base(p)}>
    <path d="M4 11V7.2a4 4 0 1 1 8 0V11l1.2 1.6H2.8L4 11Z" />
    <path d="M6.6 14.2h2.8" />
  </svg>
);
export const Copy = (p: P) => (
  <svg {...base(p)}>
    <rect x="5.4" y="5.4" width="8" height="8" rx="1.6" />
    <path d="M10.6 5.4V3.8a1.6 1.6 0 0 0-1.6-1.6H3.8a1.6 1.6 0 0 0-1.6 1.6V9a1.6 1.6 0 0 0 1.6 1.6h1.6" />
  </svg>
);
export const Check = (p: P) => (
  <svg {...base(p)}>
    <path d="m3.2 8.4 3 3 6.6-7" />
  </svg>
);
export const Chevron = (p: P) => (
  <svg {...base(p)}>
    <path d="m4 6 4 4 4-4" />
  </svg>
);
