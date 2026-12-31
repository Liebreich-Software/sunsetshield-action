resource "aws_db_instance" "prod_postgres" {
  identifier     = "acme-prod-db"
  engine         = "postgres"
  engine_version = "14.22"
  instance_class = "db.r6g.2xlarge"
  multi_az       = true
}

resource "aws_elasticache_replication_group" "prod_redis" {
  replication_group_id = "acme-prod-cache"
  engine               = "redis"
  engine_version       = "6.2"
  node_type            = "cache.r6g.large"
  num_cache_clusters   = 2
}
