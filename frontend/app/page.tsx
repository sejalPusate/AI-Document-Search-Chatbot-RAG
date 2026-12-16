import { cookies } from "next/headers";
import { redirect } from "next/navigation";
import { Session } from "@/components/session";

export default async function Home() {
  const jar = await cookies();
  if (!jar.has("__Host-knowvia-access") && !jar.has("__Host-knowvia-refresh")) {
    redirect("/login");
  }
  return <Session />;
}
