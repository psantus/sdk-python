locals {
  tags = {
    Project     = "strands-adhocracy"
    Purpose     = "integration-test"
    Environment = "test"
    ManagedBy   = "terraform"
    Deployment  = var.deployment_id
  }
}

# One on-demand table holds every blackboard session. The key layout is documented in
# strands.experimental.adhocracy.dynamodb.
resource "aws_dynamodb_table" "board" {
  name         = "adhocracy-board-${var.deployment_id}"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "pk"
  range_key    = "sk"

  attribute {
    name = "pk"
    type = "S"
  }

  attribute {
    name = "sk"
    type = "S"
  }

  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }

  server_side_encryption {
    enabled = true
  }
}

# Least-privilege permissions for a squad member runtime or the host.
data "aws_iam_policy_document" "board_access" {
  statement {
    sid    = "BoardReadWrite"
    effect = "Allow"
    actions = [
      "dynamodb:GetItem",
      "dynamodb:PutItem",
      "dynamodb:UpdateItem",
      "dynamodb:Query",
    ]
    resources = [aws_dynamodb_table.board.arn]
  }
}

resource "aws_iam_policy" "board_access" {
  name        = "adhocracy-board-access-${var.deployment_id}"
  description = "Read and write the Adhocracy blackboard table."
  policy      = data.aws_iam_policy_document.board_access.json
}
