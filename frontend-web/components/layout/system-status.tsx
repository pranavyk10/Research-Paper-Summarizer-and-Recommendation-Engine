"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Database, RefreshCw, Wifi, WifiOff } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Skeleton } from "@/components/ui/skeleton";
import { getHealth, getRecommendStatus, rebuildIndex } from "@/lib/api";

export function SystemStatus() {
  const queryClient = useQueryClient();
  const [rebuildOpen, setRebuildOpen] = useState(false);

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: getHealth,
    refetchInterval: 60_000,
    retry: 1,
  });

  const indexQuery = useQuery({
    queryKey: ["recommend-status"],
    queryFn: getRecommendStatus,
    refetchInterval: 60_000,
    retry: 1,
  });

  const rebuildMutation = useMutation({
    mutationFn: rebuildIndex,
    onSuccess: () => {
      toast.success("FAISS index rebuild started");
      queryClient.invalidateQueries({ queryKey: ["recommend-status"] });
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const isHealthy = healthQuery.isSuccess;
  const indexedCount =
    indexQuery.data?.indexed_papers ??
    indexQuery.data?.paper_count ??
    0;

  return (
    <div className="space-y-3 rounded-xl border border-border/60 bg-muted/20 p-3">
      <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
        System
      </p>

      {healthQuery.isLoading ? (
        <Skeleton className="h-4 w-full" />
      ) : (
        <div className="flex items-center gap-2 text-sm">
          {isHealthy ? (
            <Wifi className="h-4 w-4 text-emerald-400" />
          ) : (
            <WifiOff className="h-4 w-4 text-destructive" />
          )}
          <span>{isHealthy ? "Backend online" : "Backend offline"}</span>
        </div>
      )}

      {indexQuery.isLoading ? (
        <Skeleton className="h-4 w-full" />
      ) : (
        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          <Database className="h-4 w-4" />
          <span>{indexedCount} papers indexed</span>
        </div>
      )}

      <Dialog open={rebuildOpen} onOpenChange={setRebuildOpen}>
        <DialogTrigger
          render={
            <Button
              variant="outline"
              size="sm"
              className="w-full"
              disabled={!isHealthy || rebuildMutation.isPending}
            />
          }
        >
          <RefreshCw className={rebuildMutation.isPending ? "animate-spin" : ""} />
          Rebuild Index
        </DialogTrigger>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Rebuild FAISS Index?</DialogTitle>
            <DialogDescription>
              This re-indexes all papers in the database for semantic search and
              recommendations. It may take a few minutes.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button
              onClick={() => {
                rebuildMutation.mutate(undefined, {
                  onSuccess: () => setRebuildOpen(false),
                });
              }}
              disabled={rebuildMutation.isPending}
            >
              {rebuildMutation.isPending ? "Rebuilding..." : "Confirm Rebuild"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
