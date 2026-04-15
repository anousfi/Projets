provider "aws" {
  region = "eu-west-3"
  profile = "terraform-user"
}

resource "aws_instance" "hadoop" {
  ami           = "ami-007dcf089b8078f1a" # Ubuntu (Ubuntu 24.04 LTS)
  instance_type = "t3.micro"
  availability_zone = "eu-west-3a"

  key_name = aws_key_pair.deployer.key_name

  security_groups = [aws_security_group.sg.name]

  user_data = <<-EOF
              #!/bin/bash
              apt update -y
              apt install -y openjdk-11-jdk wget ssh

              # Formater le disque
              mkfs -t ext4 /dev/xvdh

              # Créer dossier
              mkdir /data

              # Monter
              mount /dev/xvdh /data

              # Monter automatiquement au reboot
              echo "/dev/xvdh /data ext4 defaults,nofail 0 2" >> /etc/fstab

              # Installer Hadoop
              wget https://downloads.apache.org/hadoop/common/hadoop-3.3.6/hadoop-3.3.6.tar.gz
              tar -xzf hadoop-3.3.6.tar.gz
              mv hadoop-3.3.6 /opt/hadoop

              echo "export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64" >> /etc/profile
              EOF

  tags = {
    Name = "Hadoop-TP"
  }
}

resource "aws_ebs_volume" "hadoop_data" {
  availability_zone = "eu-west-3a"
  size              = 10
}

resource "aws_volume_attachment" "ebs_attach" {
  device_name = "/dev/sdh"
  volume_id   = aws_ebs_volume.hadoop_data.id
  instance_id = aws_instance.hadoop.id
}

resource "aws_security_group" "sg" {
  name = "hadoop-sg"

  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
    egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_key_pair" "deployer" {
  key_name   = "aws-hadoop-key"
  public_key = file("aws-hadoop.pub")
}