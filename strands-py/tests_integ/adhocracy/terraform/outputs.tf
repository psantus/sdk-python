output "table_name" {
  value = aws_dynamodb_table.board.name
}

output "access_policy_arn" {
  value = aws_iam_policy.board_access.arn
}
