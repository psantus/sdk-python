variable "region" {
  type    = string
  default = "us-east-1"
}

variable "profile" {
  type    = string
  default = "ml-training"
}

variable "deployment_id" {
  description = "Suffix that names and tags every resource of one test deployment."
  type        = string
  default     = "test"
}
