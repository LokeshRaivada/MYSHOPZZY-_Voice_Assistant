import React from 'react';

export function HeitsLogo({ size = 36 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-label="HEITS AI Logo"
      className="heits-logo-svg"
    >
      <defs>
        <linearGradient id="heitsGrad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#0F2942" />
          <stop offset="55%" stopColor="#1D4ED8" />
          <stop offset="100%" stopColor="#0EA5E9" />
        </linearGradient>
      </defs>
      <rect width="40" height="40" rx="11" fill="url(#heitsGrad)" />
      <path
        d="M12 13V27M12 20H20M20 13V27"
        stroke="white"
        strokeWidth="2.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M25 16.5V23.5M28.5 13.5V26.5M32 18V22"
        stroke="#7DD3FC"
        strokeWidth="2.2"
        strokeLinecap="round"
      />
    </svg>
  );
}

export default HeitsLogo;
