import { AuthForm } from "@/components/auth-form";

export default async function Login({
  searchParams,
}: {
  searchParams: Promise<{ expired?: string }>;
}) {
  return (
    <AuthForm mode="login" expired={(await searchParams).expired === "1"} />
  );
}
