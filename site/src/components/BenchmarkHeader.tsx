import Image from "next/image";
import { dataset, paper, repository } from "@/data/benchmark";
import styles from "./BenchmarkHeader.module.css";

export function BenchmarkHeader({ className }: { className: string }) {
  return (
    <header className={className}>
      <a href="https://www.runpulse.com/research" target="_blank" rel="noopener noreferrer">
        <Image src="/pulse-labs.svg" alt="Pulse Labs" width={952} height={200} unoptimized priority />
      </a>
      <nav aria-label="Benchmark resources" className={styles.resources}>
        <a href={dataset} target="_blank" rel="noopener noreferrer">
          Dataset
        </a>
        <a href={repository} target="_blank" rel="noopener noreferrer">
          GitHub
        </a>
        <a href={paper} target="_blank" rel="noopener noreferrer">
          Paper
        </a>
      </nav>
    </header>
  );
}
