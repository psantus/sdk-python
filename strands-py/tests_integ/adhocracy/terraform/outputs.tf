output "table_name" {
  value = aws_dynamodb_table.board.name
}

output "access_policy_arn" {
  value = aws_iam_policy.board_access.arn
}

output "runtime_arns" {
  description = "AgentCore runtime ARN of each squad member, keyed by role."
  value       = { for role, runtime in aws_bedrockagentcore_agent_runtime.member : role => runtime.agent_runtime_arn }
}
