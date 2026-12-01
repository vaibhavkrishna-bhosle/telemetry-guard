import type { Metadata } from "next";
import { StreamScreen } from "@/components/stream/StreamScreen";

export const metadata: Metadata = { title: "Live stream | telemetry-guard" };

export default function StreamPage() {
  return <StreamScreen />;
}
