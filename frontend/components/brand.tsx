export function Mark({ size = 34 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      aria-hidden="true"
      className="shrink-0 rounded-[28%] ring-1 ring-border"
    >
      <rect width="40" height="40" rx="11" fill="var(--charcoal)" />
      <path
        d="M11 10v20m1-9 10-7m-5 4 11 12"
        fill="none"
        stroke="white"
        strokeWidth="4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="27" cy="10" r="4.6" fill="var(--gold)" />
    </svg>
  );
}

export function KnowledgeArt() {
  return (
    <svg
      viewBox="0 0 260 146"
      aria-hidden="true"
      className="art"
      fill="none"
      stroke="currentColor"
      strokeWidth="2.3"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <ellipse
        cx="130"
        cy="130"
        rx="71"
        ry="6"
        fill="var(--muted)"
        stroke="none"
      />
      <path
        d="M72 108C-8 113 25 67 84 50M177 34c72-6 72 29 12 53"
        strokeDasharray="3 5"
        opacity=".5"
        strokeWidth="1.4"
      />
      <circle cx="38" cy="77" r="4" fill="var(--gold)" strokeWidth="1.6" />
      <circle cx="221" cy="71" r="3" fill="var(--card)" strokeWidth="1.6" />
      <g transform="rotate(-12 124 77)">
        <path
          d="M78 39h29l10 11h49q6 0 6 6v57H72V45q0-6 6-6Z"
          fill="var(--gold)"
        />
        <rect x="93" y="32" width="68" height="78" rx="5" fill="var(--paper)" />
      </g>
      <g transform="rotate(8 137 68)">
        <path d="M109 21h46l17 17v66h-69V27q0-6 6-6Z" fill="var(--paper)" />
        <path d="M155 21v13q0 4 4 4h13" fill="var(--silver)" />
        <path d="M115 39h21m-21 10h43m-43 9h35" />
      </g>
      <path
        d="M67 71q-1-6 5-6h40l8 8h58q6 0 5 6l-7 39q-1 6-7 6H85q-6 0-7-6Z"
        fill="var(--gold)"
      />
      <path d="M74 71h35m-29 9 8 36" stroke="white" opacity=".75" />
      <path d="M100 103v-9l10-6 11 6v9l-11 6Z" strokeWidth="2" />
      <path d="m100 94 10 6 11-6m-11 6v9" />
      <g strokeWidth="3">
        <path d="m183 104 19 17" strokeWidth="8" />
        <path d="m187 108 18 16" stroke="var(--ink)" strokeWidth="13" />
        <circle cx="166" cy="89" r="27" fill="var(--paper)" />
        <circle cx="166" cy="89" r="21" strokeWidth="1.6" />
        <path d="M154 87q1-8 10-10" strokeWidth="3" stroke="var(--gold)" />
      </g>
      <path
        d="M68 19q1 10 10 11-9 1-10 11-1-10-10-11 9-1 10-11Z"
        fill="var(--gold)"
        strokeWidth="1.7"
      />
      <path d="M196 23v12m-6-6h12M48 115v9m-4-4h8" strokeWidth="1.7" />
    </svg>
  );
}
