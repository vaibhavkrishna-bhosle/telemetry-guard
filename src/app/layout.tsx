import type { Metadata } from "next";
import { IBM_Plex_Sans, Outfit } from "next/font/google";
import { ConsoleProvider } from "@/components/console/ConsoleProvider";
import { TopBar } from "@/components/TopBar";
import "./globals.css";

const outfit = Outfit({ variable: "--font-outfit", subsets: ["latin"] });

const plex = IBM_Plex_Sans({
  variable: "--font-plex",
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
});

export const metadata: Metadata = {
  title: "telemetry-guard | Satellite telemetry mission control",
  description: "Hybrid fault and cyber-attack detection for satellite telemetry.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${outfit.variable} ${plex.variable} antialiased`}>
      <body className="min-h-screen">
        <ConsoleProvider>
          <TopBar />
          <main className="mx-auto max-w-[100rem] space-y-4 px-4 py-4">{children}</main>
        </ConsoleProvider>
      </body>
    </html>
  );
}
