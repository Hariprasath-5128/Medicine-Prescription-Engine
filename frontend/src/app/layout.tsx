import type { Metadata } from "next";
import { Inter } from "next/font/google";
import { Header } from "@/components/Header";
import "./globals.css";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "Medicine Prescription Engine",
  description:
    "Evidence-grounded medication decision support: symptom analysis with citations traced to their original sources. Research use only.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    // Light-only by design - a clinical tool should look the same everywhere.
    <html lang="en" className={`${inter.variable} h-full antialiased`}>
      {/*
        h-full, not min-h-full. With min-h-full the body grows past the window,
        so the *page* scrolls and the thread viewport never overflows - and
        assistant-ui's autoScroll, which scrolls its own viewport element, has
        nothing to scroll. Streaming replies then ran off the bottom of the
        screen. overflow-hidden keeps the scroll inside the viewport, where the
        scroll-to-bottom button also lives. print:h-auto so the report document
        is not clipped to one screen when printed.
      */}
      <body className="flex h-full flex-col overflow-hidden print:h-auto print:overflow-visible">
        <Header />
        <main className="flex min-h-0 flex-1 flex-col">{children}</main>
      </body>
    </html>
  );
}
