import type { Metadata } from "next";
import { PlaygroundScreen } from "@/components/playground/PlaygroundScreen";

export const metadata: Metadata = { title: "Playground | telemetry-guard" };

export default function PlaygroundPage() {
  return <PlaygroundScreen />;
}
