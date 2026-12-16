import { forward } from "@/lib/server/backend";

// Always evaluated per request: this is live monitoring data.
export const dynamic = "force-dynamic";

export async function GET(request: Request, ctx: RouteContext<"/api/proxy/[...path]">) {
  const { path } = await ctx.params;
  return forward(request, path);
}

export async function POST(request: Request, ctx: RouteContext<"/api/proxy/[...path]">) {
  const { path } = await ctx.params;
  return forward(request, path);
}
