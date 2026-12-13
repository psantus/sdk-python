# Four Adhocracy squad members, each hosted as an A2A server on AgentCore Runtime (direct code deployment).
# Build the package first with ../agentcore/build_package.sh. Every runtime shares the DynamoDB board in main.tf.

variable "package_path" {
  description = "Path of the zip built by agentcore/build_package.sh."
  type        = string
  default     = "../../../build/agentcore/adhocracy-worker.zip"
}

variable "scenario" {
  description = "Frozen scenario the workers analyze: agreement or conflict."
  type        = string
  default     = "conflict"
}

variable "roles" {
  description = "Squad member roles. Each becomes one runtime."
  type        = set(string)
  default     = ["security", "performance", "reliability", "cost"]
}

data "aws_caller_identity" "current" {}

locals {
  account_id = data.aws_caller_identity.current.account_id
}

resource "aws_s3_bucket" "code" {
  bucket        = "adhocracy-code-${local.account_id}-${var.deployment_id}"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "code" {
  bucket                  = aws_s3_bucket.code.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "code" {
  bucket = aws_s3_bucket.code.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_versioning" "code" {
  bucket = aws_s3_bucket.code.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_object" "package" {
  depends_on  = [aws_s3_bucket_versioning.code]
  bucket      = aws_s3_bucket.code.id
  key         = "adhocracy-worker/package.zip"
  source      = var.package_path
  source_hash = filemd5(var.package_path)
}

data "aws_iam_policy_document" "runtime_trust" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["bedrock-agentcore.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [local.account_id]
    }
  }
}

resource "aws_iam_role" "runtime" {
  name               = "adhocracy-runtime-${var.deployment_id}"
  assume_role_policy = data.aws_iam_policy_document.runtime_trust.json
}

data "aws_iam_policy_document" "runtime_access" {
  statement {
    sid       = "ReadCodePackage"
    actions   = ["s3:GetObject", "s3:GetObjectVersion"]
    resources = ["${aws_s3_bucket.code.arn}/*"]
  }

  statement {
    sid = "InvokeNovaPro"
    actions = [
      "bedrock:InvokeModel",
      "bedrock:InvokeModelWithResponseStream",
    ]
    resources = [
      "arn:aws:bedrock:*::foundation-model/amazon.nova-pro-v1:0",
      "arn:aws:bedrock:${var.region}:${local.account_id}:inference-profile/us.amazon.nova-pro-v1:0",
    ]
  }

  statement {
    sid = "Logs"
    actions = [
      "logs:CreateLogGroup",
      "logs:CreateLogStream",
      "logs:PutLogEvents",
      "logs:DescribeLogStreams",
    ]
    resources = ["arn:aws:logs:${var.region}:${local.account_id}:log-group:/aws/bedrock-agentcore/runtimes/*"]
  }

  statement {
    sid       = "WorkloadIdentity"
    actions   = ["bedrock-agentcore:GetWorkloadAccessToken"]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "runtime_access" {
  name   = "runtime-access"
  role   = aws_iam_role.runtime.id
  policy = data.aws_iam_policy_document.runtime_access.json
}

resource "aws_iam_role_policy_attachment" "runtime_board" {
  role       = aws_iam_role.runtime.name
  policy_arn = aws_iam_policy.board_access.arn
}

resource "aws_bedrockagentcore_agent_runtime" "member" {
  for_each = var.roles

  agent_runtime_name = "adhocracy_${each.key}_${var.deployment_id}"
  description        = "Adhocracy squad member: ${each.key}"
  role_arn           = aws_iam_role.runtime.arn

  agent_runtime_artifact {
    code_configuration {
      runtime     = "PYTHON_3_13"
      entry_point = ["worker_app.py"]

      code {
        s3 {
          bucket     = aws_s3_bucket.code.id
          prefix     = aws_s3_object.package.key
          version_id = aws_s3_object.package.version_id
        }
      }
    }
  }

  network_configuration {
    network_mode = "PUBLIC"
  }

  protocol_configuration {
    server_protocol = "A2A"
  }

  lifecycle_configuration {
    idle_runtime_session_timeout = 300
    max_lifetime                 = 1800
  }

  environment_variables = {
    MEMBER_ROLE = each.key
    SCENARIO    = var.scenario
    BOARD_TABLE = aws_dynamodb_table.board.name
  }

  depends_on = [aws_iam_role_policy.runtime_access, aws_iam_role_policy_attachment.runtime_board]
}
