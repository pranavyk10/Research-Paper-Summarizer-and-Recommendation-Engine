import { Skeleton } from "@/components/ui/skeleton";

export function PaperCardSkeleton() {
  return (
    <div className="rounded-xl border border-border/60 bg-card/50 p-5">
      <Skeleton className="h-5 w-3/4" />
      <Skeleton className="mt-3 h-4 w-1/2" />
      <div className="mt-4 flex gap-2">
        <Skeleton className="h-5 w-16" />
        <Skeleton className="h-5 w-16" />
      </div>
      <Skeleton className="mt-4 h-16 w-full" />
    </div>
  );
}

export function PaperGridSkeleton({ count = 3 }: { count?: number }) {
  return (
    <div className="grid gap-4">
      {Array.from({ length: count }).map((_, i) => (
        <PaperCardSkeleton key={i} />
      ))}
    </div>
  );
}
