variable "aws_region" {
  description = "AWS region for SkyCrew ECS Fargate + ALB deployment."
  type        = string
  default     = "ap-south-1"
}

variable "name_prefix" {
  description = "Resource name prefix matching skycrew* IAM policy scope."
  type        = string
  default     = "skycrew"
}

variable "skycrew_image_tag" {
  description = "Immutable image tag (e.g. git SHA or semver) for the skycrew FastAPI container in ECR."
  type        = string
  default     = "v0.1.0"
}

variable "px4_image_tag" {
  description = "Immutable image tag for the mirrored px4io/px4-sitl image in ECR."
  type        = string
  default     = "v1.18.0"
}

variable "task_cpu" {
  description = "Fargate task CPU units (1024 = 1 vCPU)."
  type        = number
  default     = 1024
}

variable "task_memory" {
  description = "Fargate task memory in MiB."
  type        = number
  default     = 2048
}

variable "desired_count" {
  description = "Desired number of Fargate tasks (set to 1 once ECR images + secret values exist)."
  type        = number
  default     = 1
}

variable "sop_store_backend" {
  description = "SOP knowledge store backend (local SQLite FTS5 or pinecone)."
  type        = string
  default     = "local"
}

variable "vision_backend" {
  description = "Perception VLM backend (gemini or aerial_vlm)."
  type        = string
  default     = "gemini"
}

variable "skycrew_db_path" {
  description = "SQLite state path inside the container (ephemeral /tmp by default; mount EFS for persistence across task restarts)."
  type        = string
  default     = "/tmp/skycrew_state.db"
}

variable "api_throttling_burst_limit" {
  description = "API Gateway HTTP API default route burst limit."
  type        = number
  default     = 50
}

variable "api_throttling_rate_limit" {
  description = "API Gateway HTTP API default route steady-state requests per second."
  type        = number
  default     = 25
}
