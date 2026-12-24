import { coverFonts } from "../coverFonts";
import { Reader } from "./Reader";
import { documentLocation } from "./records";
import s from "./Reader.module.css";

export const metadata = { title: "Documents" };

export default async function Documents({ searchParams }: PageProps<"/documents">) {
  return (
    <main id="main" className={`${coverFonts} ${s.reader}`}>
      <Reader {...documentLocation(await searchParams)} />
    </main>
  );
}
