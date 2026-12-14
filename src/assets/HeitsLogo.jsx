import React from 'react';

export function MyShopzzyLogo({ size = 36 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-label="MyShopzzy AI Logo"
      className="myshopzzy-logo-svg"
    >
      <defs>
        <linearGradient id="myshopzzyGrad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#0F2942" />
          <stop offset="55%" stopColor="#1D4ED8" />
          <stop offset="100%" stopColor="#0EA5E9" />
        </linearGradient>
      </defs>
      <rect width="40" height="40" rx="11" fill="url(#myshopzzyGrad)" />
      <path
        d="M14 14.5C14 11.8 16.6 10 20 10C23.4 10 26 11.8 26 14.5"
        stroke="#7DD3FC"
        strokeWidth="2.2"
        strokeLinecap="round"
      />
      <rect
        x="10.5"
        y="14.5"
        width="19"
        height="15.5"
        rx="4"
        stroke="white"
        strokeWidth="2.2"
      />
      <path
        d="M16 20V24.5M20 18V26M24 20.5V24"
        stroke="#7DD3FC"
        strokeWidth="2.2"
        strokeLinecap="round"
      />
    </svg>
  );
}

export const HeitsLogo = MyShopzzyLogo;

export default MyShopzzyLogo;
