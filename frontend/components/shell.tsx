"use client";

import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, BarChart3, CandlestickChart, GitBranch, LayoutDashboard, Menu, MoveVertical, Radio, RotateCcw, Route, TrendingUp, Wallet } from "lucide-react";
import { api, isMock, isStatic } from "@/lib/api";
import { useRequest, useToday } from "./shared";

function SnapshotBadge() {
  useRequest(api.today);
  const latest = useToday();
  return <Badge variant="outline" className="muted">Snapshot{latest?.asof && ` · ${latest.asof}`}</Badge>;
}

export function Shell({ children }: { children: React.ReactNode }) {
  const [menuOpen, setMenuOpen] = useState(false);
  const path = usePathname();
  const tickerPage = path.startsWith("/ticker/");
  const links = [
    { href: "/", label: "Overview", Icon: LayoutDashboard },
    { href: "/today", label: "Today", Icon: Radio },
    { href: "/range", label: "Range", Icon: MoveVertical },
    { href: "/replay", label: "Replay", Icon: RotateCcw },
    { href: "/model", label: "Model", Icon: BarChart3 },
    { href: "/strategy", label: "Strategy", Icon: TrendingUp },
    { href: "/paper", label: "Paper trading", Icon: Wallet },
    { href: "/pipeline", label: "Pipeline", Icon: GitBranch },
    { href: "/roadmap", label: "Roadmap", Icon: Route },
  ];
  const navigation = (onSelect?: () => void) => links.map(({ href, label, Icon }) => {
    const active = path === href;
    return <Link key={href} href={href} onClick={onSelect} aria-current={active ? "page" : undefined} className={active ? "active" : ""}>
      {tickerPage && href === "/" ? <CandlestickChart size={19} aria-hidden /> : <Icon size={19} aria-hidden />}<span>{label}</span>
    </Link>;
  });
  return <div className="shell">
    <header className="brand"><Link href="/"><Activity size={23} aria-hidden /> <span>Market Signal Lab</span></Link>
      {isMock && <Badge className="mock">MOCK DATA</Badge>}
      {isStatic && <SnapshotBadge />}
      <div className="mobile-menu">
        <Sheet open={menuOpen} onOpenChange={setMenuOpen}>
          <SheetTrigger asChild><Button variant="outline" size="icon" aria-label="Open navigation"><Menu /></Button></SheetTrigger>
          <SheetContent side="right" className="w-[min(85vw,22rem)]">
            <SheetHeader><SheetTitle>Market Signal Lab</SheetTitle><SheetDescription className="sr-only">Dashboard navigation</SheetDescription></SheetHeader>
            <Separator />
            <nav className="sheet-links" aria-label="Mobile dashboard">{navigation(() => setMenuOpen(false))}</nav>
          </SheetContent>
        </Sheet>
      </div>
    </header>
    <nav className="navigation" aria-label="Dashboard">
      {navigation()}
    </nav>
    <main>{children}</main>
  </div>;
}
