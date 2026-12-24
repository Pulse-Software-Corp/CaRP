import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  devIndicators: false,
  async rewrites() {
    return [
      { source: "/results", destination: "/" },
      { source: "/methodology", destination: "/" },
      { source: "/documents/compare", destination: "/documents" },
    ];
  },
};

export default nextConfig;
