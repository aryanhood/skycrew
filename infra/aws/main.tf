# ---------------------------------------------------------------------------
# Default VPC + Subnets
# ---------------------------------------------------------------------------

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }

  filter {
    name   = "default-for-az"
    values = ["true"]
  }
}

# ---------------------------------------------------------------------------
# ECR Repositories (SkyCrew API + required PX4 SITL mirror)
# ---------------------------------------------------------------------------

resource "aws_ecr_repository" "skycrew" {
  name                 = var.name_prefix
  image_tag_mutability = "IMMUTABLE"
  force_delete         = true

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "skycrew" {
  repository = aws_ecr_repository.skycrew.name

  policy = jsonencode({
    rules = [
      {
        rulePriority = 1
        description  = "Expire untagged images older than 7 days"
        selection = {
          tagStatus   = "untagged"
          countType   = "sinceImagePushed"
          countUnit   = "days"
          countNumber = 7
        }
        action = {
          type = "expire"
        }
      },
      {
        rulePriority = 2
        description  = "Keep the most recent 15 tagged SkyCrew images"
        selection = {
          tagStatus   = "any"
          countType   = "imageCountMoreThan"
          countNumber = 15
        }
        action = {
          type = "expire"
        }
      }
    ]
  })
}

resource "aws_ecr_repository" "px4" {
  name                 = "${var.name_prefix}-px4"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = true

  image_scanning_configuration {
    scan_on_push = false
  }
}

resource "aws_ecr_lifecycle_policy" "px4" {
  repository = aws_ecr_repository.px4.name

  policy = jsonencode({
    rules = [
      {
        rulePriority = 1
        description  = "Expire untagged PX4 mirror images older than 7 days"
        selection = {
          tagStatus   = "untagged"
          countType   = "sinceImagePushed"
          countUnit   = "days"
          countNumber = 7
        }
        action = {
          type = "expire"
        }
      },
      {
        rulePriority = 2
        description  = "Keep the most recent 5 PX4 mirror images"
        selection = {
          tagStatus   = "any"
          countType   = "imageCountMoreThan"
          countNumber = 5
        }
        action = {
          type = "expire"
        }
      }
    ]
  })
}

# ---------------------------------------------------------------------------
# Secrets Manager Empty Shell ONLY (real keys entered by user in AWS Console)
# ---------------------------------------------------------------------------

resource "aws_secretsmanager_secret" "app_secrets" {
  name                    = "${var.name_prefix}/prod/secrets"
  description             = "SkyCrew runtime API secrets JSON (populated manually in AWS Console)."
  recovery_window_in_days = 0
}

# ---------------------------------------------------------------------------
# CloudWatch Logs
# ---------------------------------------------------------------------------

resource "aws_cloudwatch_log_group" "skycrew" {
  name              = "/ecs/${var.name_prefix}"
  retention_in_days = 7
}

resource "aws_cloudwatch_log_group" "apigw_access" {
  name              = "/aws/apigateway/${var.name_prefix}-http-api"
  retention_in_days = 7
}

# ---------------------------------------------------------------------------
# IAM Roles for ECS Fargate Task Execution & Runtime Task
# ---------------------------------------------------------------------------

data "aws_iam_policy_document" "ecs_tasks_assume" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "ecs_execution" {
  name               = "${var.name_prefix}-ecs-execution-role"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_assume.json
}

resource "aws_iam_role_policy_attachment" "ecs_execution_managed" {
  role       = aws_iam_role.ecs_execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_iam_role_policy" "ecs_execution_secrets" {
  name = "${var.name_prefix}-read-secrets"
  role = aws_iam_role.ecs_execution.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["secretsmanager:GetSecretValue"]
        Resource = aws_secretsmanager_secret.app_secrets.arn
      }
    ]
  })
}

resource "aws_iam_role" "ecs_task" {
  name               = "${var.name_prefix}-ecs-task-role"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_assume.json
}

# ---------------------------------------------------------------------------
# Security Groups: VPC Link -> internal ALB -> ECS Task (8000 only)
# ---------------------------------------------------------------------------

resource "aws_security_group" "vpc_link" {
  name        = "${var.name_prefix}-vpc-link-sg"
  description = "Security group for API Gateway HTTP API VPC Link."
  vpc_id      = data.aws_vpc.default.id
}

resource "aws_security_group" "alb" {
  name        = "${var.name_prefix}-alb-sg"
  description = "Allow HTTP inbound only from SkyCrew API Gateway VPC Link."
  vpc_id      = data.aws_vpc.default.id
}

resource "aws_security_group" "ecs_task" {
  name        = "${var.name_prefix}-ecs-task-sg"
  description = "Allow port 8000 only from SkyCrew ALB; outbound HTTPS for APIs/ECR."
  vpc_id      = data.aws_vpc.default.id
}

resource "aws_vpc_security_group_egress_rule" "vpc_link_to_alb" {
  security_group_id            = aws_security_group.vpc_link.id
  referenced_security_group_id = aws_security_group.alb.id
  from_port                    = 80
  to_port                      = 80
  ip_protocol                  = "tcp"
  description                  = "HTTP from API Gateway VPC Link to internal ALB"
}

resource "aws_vpc_security_group_ingress_rule" "alb_from_vpc_link" {
  security_group_id            = aws_security_group.alb.id
  referenced_security_group_id = aws_security_group.vpc_link.id
  from_port                    = 80
  to_port                      = 80
  ip_protocol                  = "tcp"
  description                  = "HTTP from API Gateway VPC Link only"
}

resource "aws_vpc_security_group_egress_rule" "alb_to_ecs_task" {
  security_group_id            = aws_security_group.alb.id
  referenced_security_group_id = aws_security_group.ecs_task.id
  from_port                    = 8000
  to_port                      = 8000
  ip_protocol                  = "tcp"
  description                  = "Forward traffic to SkyCrew FastAPI container"
}

resource "aws_vpc_security_group_ingress_rule" "ecs_task_from_alb" {
  security_group_id            = aws_security_group.ecs_task.id
  referenced_security_group_id = aws_security_group.alb.id
  from_port                    = 8000
  to_port                      = 8000
  ip_protocol                  = "tcp"
  description                  = "HTTP 8000 from SkyCrew ALB only"
}

resource "aws_vpc_security_group_egress_rule" "ecs_task_outbound" {
  security_group_id = aws_security_group.ecs_task.id
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "-1"
  description       = "Allow outbound HTTPS to Gemini, Pinecone, LangSmith APAC, and ECR"
}

# ---------------------------------------------------------------------------
# Internal Application Load Balancer + Target Group + HTTP Listener
# ---------------------------------------------------------------------------

resource "aws_lb" "skycrew" {
  name               = "${var.name_prefix}-alb"
  internal           = true
  load_balancer_type = "application"
  security_groups    = [aws_security_group.alb.id]
  subnets            = data.aws_subnets.default.ids
  idle_timeout       = 65
}

resource "aws_lb_target_group" "skycrew" {
  name        = "${var.name_prefix}-tg"
  port        = 8000
  protocol    = "HTTP"
  target_type = "ip"
  vpc_id      = data.aws_vpc.default.id

  health_check {
    enabled             = true
    path                = "/health"
    matcher             = "200"
    interval            = 30
    timeout             = 5
    healthy_threshold   = 2
    unhealthy_threshold = 3
  }
}

resource "aws_lb_listener" "http" {
  load_balancer_arn = aws_lb.skycrew.arn
  port              = 80
  protocol          = "HTTP"

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.skycrew.arn
  }
}

# ---------------------------------------------------------------------------
# API Gateway HTTP API + VPC Link V2 (HTTPS without custom domain, 30s limit)
# ---------------------------------------------------------------------------

resource "aws_apigatewayv2_vpc_link" "skycrew" {
  name               = "${var.name_prefix}-vpc-link"
  security_group_ids = [aws_security_group.vpc_link.id]
  subnet_ids         = data.aws_subnets.default.ids
}

resource "aws_apigatewayv2_api" "skycrew" {
  name          = "${var.name_prefix}-http-api"
  protocol_type = "HTTP"
  description   = "SkyCrew HTTPS endpoint via VPC Link to internal ALB (30s integration limit)."
}

resource "aws_apigatewayv2_integration" "alb" {
  api_id                 = aws_apigatewayv2_api.skycrew.id
  integration_type       = "HTTP_PROXY"
  integration_uri        = aws_lb_listener.http.arn
  integration_method     = "ANY"
  connection_type        = "VPC_LINK"
  connection_id          = aws_apigatewayv2_vpc_link.skycrew.id
  payload_format_version = "1.0"
  timeout_milliseconds   = 30000
}

resource "aws_apigatewayv2_route" "default" {
  api_id    = aws_apigatewayv2_api.skycrew.id
  route_key = "$default"
  target    = "integrations/${aws_apigatewayv2_integration.alb.id}"
}

resource "aws_apigatewayv2_stage" "default" {
  api_id      = aws_apigatewayv2_api.skycrew.id
  name        = "$default"
  auto_deploy = true

  default_route_settings {
    throttling_burst_limit = var.api_throttling_burst_limit
    throttling_rate_limit  = var.api_throttling_rate_limit
  }

  access_log_settings {
    destination_arn = aws_cloudwatch_log_group.apigw_access.arn
    format = jsonencode({
      requestId        = "$context.requestId"
      sourceIp         = "$context.identity.sourceIp"
      requestTime      = "$context.requestTime"
      httpMethod       = "$context.httpMethod"
      routeKey         = "$context.routeKey"
      status           = "$context.status"
      responseLatency  = "$context.responseLatency"
      integrationError = "$context.integrationErrorMessage"
    })
  }
}

# ---------------------------------------------------------------------------
# ECS Fargate Cluster, 2-Container Task Definition (skycrew + px4), Service
# ---------------------------------------------------------------------------

resource "aws_ecs_cluster" "skycrew" {
  name = "${var.name_prefix}-cluster"
}

resource "aws_ecs_task_definition" "skycrew" {
  family                   = var.name_prefix
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = tostring(var.task_cpu)
  memory                   = tostring(var.task_memory)
  execution_role_arn       = aws_iam_role.ecs_execution.arn
  task_role_arn            = aws_iam_role.ecs_task.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "X86_64"
  }

  # NOTE on SQLite persistence: SKYCREW_DB_PATH defaults to /tmp/skycrew_state.db on
  # Fargate ephemeral task storage (wiped on task replacement). Mount an EFS volume
  # and point SKYCREW_DB_PATH / SKYCREW_LOCAL_SOP_DB to the EFS mount for durable
  # audit ledger, mission history, and HITL checkpoints across task restarts.
  container_definitions = jsonencode([
    {
      name      = "skycrew"
      image     = "${aws_ecr_repository.skycrew.repository_url}:${var.skycrew_image_tag}"
      essential = true
      dependsOn = [
        {
          containerName = "px4"
          condition     = "HEALTHY"
        }
      ]
      portMappings = [
        {
          containerPort = 8000
          hostPort      = 8000
          protocol      = "tcp"
        }
      ]
      environment = [
        { name = "MAVSDK_ADDRESS", value = "udpout://127.0.0.1:14580" },
        { name = "SOP_STORE_BACKEND", value = var.sop_store_backend },
        { name = "VISION_BACKEND", value = var.vision_backend },
        { name = "SKYCREW_DB_PATH", value = var.skycrew_db_path },
        { name = "LANGSMITH_ENDPOINT", value = "https://apac.api.smith.langchain.com" },
        { name = "LANGSMITH_PROJECT", value = "skycrew" },
        { name = "PINECONE_INDEX", value = "skycrew-sops" },
        { name = "GEMINI_MODEL", value = "gemini-2.5-flash" }
      ]
      secrets = [
        { name = "GEMINI_API_KEY", valueFrom = "${aws_secretsmanager_secret.app_secrets.arn}:GEMINI_API_KEY::" },
        { name = "PINECONE_API_KEY", valueFrom = "${aws_secretsmanager_secret.app_secrets.arn}:PINECONE_API_KEY::" },
        { name = "LANGSMITH_API_KEY", valueFrom = "${aws_secretsmanager_secret.app_secrets.arn}:LANGSMITH_API_KEY::" },
        { name = "SKYCREW_API_KEY", valueFrom = "${aws_secretsmanager_secret.app_secrets.arn}:SKYCREW_API_KEY::" }
      ]
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.skycrew.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "skycrew"
        }
      }
    },
    {
      name       = "px4"
      image      = "${aws_ecr_repository.px4.repository_url}:${var.px4_image_tag}"
      essential  = true
      entryPoint = ["/opt/px4/bin/px4"]
      command    = ["-d"]
      environment = [
        { name = "PX4_SIM_MODEL", value = "sihsim_quadx" },
        { name = "PX4_NET_INTERFACE", value = "eth0" }
      ]
      healthCheck = {
        command     = ["CMD-SHELL", "grep -q px4 /proc/1/cmdline || exit 1"]
        interval    = 10
        timeout     = 5
        retries     = 5
        startPeriod = 15
      }
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.skycrew.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "px4"
        }
      }
    }
  ])
}

resource "aws_ecs_service" "skycrew" {
  name                              = "${var.name_prefix}-service"
  cluster                           = aws_ecs_cluster.skycrew.id
  task_definition                   = aws_ecs_task_definition.skycrew.arn
  desired_count                     = var.desired_count
  launch_type                       = "FARGATE"
  health_check_grace_period_seconds = 90

  network_configuration {
    subnets          = data.aws_subnets.default.ids
    security_groups  = [aws_security_group.ecs_task.id]
    assign_public_ip = true
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.skycrew.arn
    container_name   = "skycrew"
    container_port   = 8000
  }

  depends_on = [
    aws_lb_listener.http,
    aws_iam_role_policy_attachment.ecs_execution_managed,
    aws_iam_role_policy.ecs_execution_secrets
  ]
}
