terraform {
  required_version = ">= 1.6.0"

  # Ready-to-enable remote state backend (uncomment and configure bucket/key for team/CI runs):
  # backend "s3" {
  #   bucket       = "skycrew-terraform-state-<account-id>"
  #   key          = "skycrew/aws/terraform.tfstate"
  #   region       = "ap-south-1"
  #   encrypt      = true
  #   use_lockfile = true
  # }

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.80"
    }
  }
}

provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      Project   = "skycrew"
      ManagedBy = "terraform"
    }
  }
}
