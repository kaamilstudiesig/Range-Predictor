import { Toaster } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import { Shell } from "@/components/shell";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "Market Signal Lab", template: "%s · Market Signal Lab" },
  description: "Explore stock direction predictions, out-of-sample performance, and walk-forward replay.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en">
    <body className={GeistSans.variable}>
      <TooltipProvider><Shell>{children}</Shell></TooltipProvider>
      <Toaster />
    </body>
  </html>;
}
