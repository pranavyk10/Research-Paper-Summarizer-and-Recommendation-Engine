"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { useRequireAuth } from "@/hooks/use-auth";
import { useAuthStore } from "@/store/auth-store";

export default function SettingsPage() {
  const router = useRouter();
  const { isLoading } = useRequireAuth();
  const { user, logout } = useAuthStore();

  useEffect(() => {
    if (!isLoading && !user) router.push("/login");
  }, [isLoading, user, router]);

  if (isLoading || !user) {
    return (
      <div className="mx-auto max-w-lg space-y-4">
        <Skeleton className="h-8 w-48" />
        <Skeleton className="h-32 w-full" />
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-lg space-y-8">
      <div>
        <h1 className="font-heading text-3xl">Settings</h1>
        <p className="mt-2 text-muted-foreground">Manage your account and preferences.</p>
      </div>

      <div className="rounded-xl border border-border/60 bg-card/40 p-6 space-y-4">
        <div>
          <p className="text-sm text-muted-foreground">Email</p>
          <p className="font-medium">{user.email}</p>
        </div>
        <div className="grid grid-cols-2 gap-4">
          <div>
            <p className="text-sm text-muted-foreground">Summaries generated</p>
            <p className="text-2xl font-semibold text-primary">{user.summary_count}</p>
          </div>
          <div>
            <p className="text-sm text-muted-foreground">Papers saved</p>
            <p className="text-2xl font-semibold text-primary">{user.papers_saved_count}</p>
          </div>
        </div>
        <div>
          <p className="text-sm text-muted-foreground">Member since</p>
          <p>{new Date(user.created_at).toLocaleDateString()}</p>
        </div>
        <Button variant="destructive" onClick={() => { logout(); router.push("/"); }}>
          Log out
        </Button>
      </div>
    </div>
  );
}
