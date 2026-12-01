import type { Metadata } from "next";
import { TimelapseView } from "@/components/timelapse/TimelapseView";

export const metadata: Metadata = {
  title: "Time-lapse | telemetry-guard",
};

export default function TimelapsePage() {
  return <TimelapseView />;
}
