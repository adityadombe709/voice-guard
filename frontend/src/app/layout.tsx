import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "Voice Clone Guard",
  description: "Real-time detection of voice cloning impersonation",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <header className="top">
          <span className="brand">Voice Clone Guard</span>
          <nav>
            <Link href="/">Live call</Link>
            <Link href="/enrol">Enrol voices</Link>
            <Link href="/history">History</Link>
          </nav>
        </header>
        {children}
      </body>
    </html>
  );
}
