import localFont from "next/font/local";

const display = localFont({
  src: "./fonts/source-serif-4.woff2",
  weight: "200 900",
  variable: "--source-serif",
});
const text = localFont({
  src: "./fonts/hanken-grotesk.woff2",
  weight: "100 900",
  variable: "--hanken",
});
const labels = localFont({
  src: "./fonts/dm-sans.woff2",
  weight: "100 900",
  variable: "--dm-sans",
  preload: false,
});
const scores = localFont({
  src: "./fonts/ibm-plex-mono.woff2",
  weight: "400",
  variable: "--plex-mono",
  preload: false,
});

export const coverFonts = `${display.variable} ${text.variable} ${labels.variable} ${scores.variable}`;
