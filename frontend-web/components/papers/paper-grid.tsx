import { PaperCard } from "@/components/papers/paper-card";
import type { Paper } from "@/lib/types";

interface PaperGridProps {
  papers: Paper[];
  scores?: Record<string, number>;
  ranks?: Record<string, number>;
  showActions?: boolean;
}

export function PaperGrid({ papers, scores, ranks, showActions = true }: PaperGridProps) {
  return (
    <div className="grid gap-4">
      {papers.map((paper, index) => (
        <PaperCard
          key={paper.arxiv_id}
          paper={paper}
          score={scores?.[paper.arxiv_id]}
          rank={ranks?.[paper.arxiv_id]}
          showActions={showActions}
          index={index}
        />
      ))}
    </div>
  );
}
