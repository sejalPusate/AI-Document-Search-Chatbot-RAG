import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import "./globals.css";

export const metadata: Metadata = {
  title: "Knowvia AI | Knowledge Assistant",
  description: "Your organization's knowledge, one conversation away.",
};

const theme = `try {
  document.documentElement.dataset.theme = localStorage.getItem("knowvia-theme") === "dark" ? "dark" : "light";
} catch {}`;

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={GeistSans.variable} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: theme }} />
      </head>
      <body>{children}</body>
    </html>
  );
}
