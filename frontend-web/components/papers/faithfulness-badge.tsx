import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

interface FaithfulnessBadgeProps {
  score?: number;
  label?: string;
  className?: string;
}

function scoreColor(score: number) {
  if (score >= 0.8) return "border-emerald-500/30 bg-emerald-500/10 text-emerald-400";
  if (score >= 0.6) return "border-amber-500/30 bg-amber-500/10 text-amber-400";
  return "border-red-500/30 bg-red-500/10 text-red-400";
}

export function FaithfulnessBadge({ score, label, className }: FaithfulnessBadgeProps) {
  if (score === undefined && !label) return null;

  return (
    <Badge
      variant="outline"
      className={cn(
        score !== undefined ? scoreColor(score) : "",
        className,
      )}
    >
      {label ?? `Faithfulness ${Math.round((score ?? 0) * 100)}%`}
    </Badge>
  );
}
