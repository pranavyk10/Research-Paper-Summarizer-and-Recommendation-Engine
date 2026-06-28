"use client";

import { Compass } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { navItems } from "@/components/layout/sidebar-nav";
import { SystemStatus } from "@/components/layout/system-status";
import { cn } from "@/lib/utils";

export function Sidebar() {
  const pathname = usePathname();

  return (
    <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:border-r lg:border-border/60 lg:bg-card/30">
      <div className="flex h-16 items-center gap-2 border-b border-border/60 px-6">
        <Compass className="h-6 w-6 text-primary" />
        <div>
          <p className="font-heading text-lg font-semibold tracking-tight">PaperMind</p>
          <p className="text-xs text-muted-foreground">Research AI Assistant</p>
        </div>
      </div>

      <nav className="flex-1 space-y-1 p-4">
        {navItems.map(({ href, label, icon: Icon }) => {
          const active =
            href === "/" ? pathname === "/" : pathname.startsWith(href);
          return (
            <Link
              key={href}
              href={href}
              className={cn(
                "flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors",
                active
                  ? "bg-primary/15 text-primary"
                  : "text-muted-foreground hover:bg-muted/50 hover:text-foreground",
              )}
            >
              <Icon className="h-4 w-4" />
              {label}
            </Link>
          );
        })}
      </nav>

      <div className="border-t border-border/60 p-4">
        <SystemStatus />
      </div>
    </aside>
  );
}
