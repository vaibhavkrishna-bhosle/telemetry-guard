import { Details } from "@/components/console/Details";
import {
  AlertsPanel,
  DetectorPanel,
  EventsPanel,
  HistoryPanel,
  LinkPanel,
  SignalsPanel,
  SpacecraftPanel,
} from "@/components/console/Overview";
import { Hero } from "@/components/Hero";

export default function MissionControl() {
  return (
    <>
      <Hero />
      {/* On narrow screens the controls come first. */}
      <div className="grid items-start gap-4 lg:grid-cols-[17rem_minmax(0,1fr)] xl:grid-cols-[16rem_minmax(0,1fr)_17rem]">
        <div className="min-w-0 lg:order-2">
          <LinkPanel />
        </div>
        <div className="min-w-0 lg:order-1">
          <SpacecraftPanel />
        </div>
        <div className="grid min-w-0 items-start gap-4 md:grid-cols-2 lg:order-3 lg:col-span-2 xl:col-span-1 xl:grid-cols-1">
          <DetectorPanel />
          <AlertsPanel />
        </div>
      </div>
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-[minmax(0,2fr)_minmax(0,1fr)_minmax(0,1fr)]">
        <div className="grid min-w-0 md:col-span-2 xl:col-span-1">
          <SignalsPanel />
        </div>
        <HistoryPanel />
        <EventsPanel />
      </div>
      <Details />
    </>
  );
}
