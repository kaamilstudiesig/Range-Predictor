import type { ComponentPropsWithoutRef } from "react";
import { cn } from "@/lib/utils";

export function BentoGrid({ className, ...props }: ComponentPropsWithoutRef<"div">) {
  return <div className={cn("grid w-full auto-rows-auto gap-4", className)} {...props} />;
}
