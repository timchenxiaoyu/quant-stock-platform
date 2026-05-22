'use client';

import React, { useState, useEffect } from 'react';
import {
  Card,
  Row,
  Col,
  Table,
  Tag,
  Button,
  Modal,
  Form,
  Input,
  Select,
  Switch,
  Space,
  Tabs,
  Typography,
  Popconfirm,
  App,
  Tooltip,
  Badge,
} from 'antd';
import {
  PlusOutlined,
  DeleteOutlined,
  EditOutlined,
  SendOutlined,
  ReloadOutlined,
  WechatOutlined,
  MailOutlined,
  ApiOutlined,
  CheckCircleOutlined,
  CloseCircleOutlined,
  InfoCircleOutlined,
} from '@ant-design/icons';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { signalApi } from '@/services/api';

const { Title, Text, Paragraph } = Typography;

const channelConfig: Record<string, { label: string; color: string; icon: React.ReactNode }> = {
  wechat: { label: '企业微信', color: 'green', icon: <WechatOutlined /> },
  email: { label: '邮件', color: 'blue', icon: <MailOutlined /> },
  serverchan: { label: 'Server酱', color: 'orange', icon: <ApiOutlined /> },
};

export default function SignalsPage() {
  const { message } = App.useApp();
  const queryClient = useQueryClient();
  const [createOpen, setCreateOpen] = useState(false);
  const [editingConfig, setEditingConfig] = useState<any>(null);
  const [form] = Form.useForm();
  const [mounted, setMounted] = useState(false);
  useEffect(() => { setMounted(true); }, []);
  const selectedChannel = Form.useWatch('channel', form);

  const { data: configsData, isLoading: configsLoading } = useQuery({
    queryKey: ['signal-configs'],
    queryFn: signalApi.getConfigs,
  });

  const { data: logsData, isLoading: logsLoading } = useQuery({
    queryKey: ['signal-logs'],
    queryFn: () => signalApi.getLogs({ limit: 100 }),
  });

  const configs = (configsData as any)?.data || [];
  const logs = (logsData as any)?.data?.items || (logsData as any)?.data || [];

  const createMutation = useMutation({
    mutationFn: (values: any) => signalApi.createConfig(values),
    onSuccess: () => {
      message.success('推送配置已创建');
      setCreateOpen(false);
      form.resetFields();
      queryClient.invalidateQueries({ queryKey: ['signal-configs'] });
    },
    onError: () => message.error('创建失败'),
  });

  const updateMutation = useMutation({
    mutationFn: ({ id, data }: { id: number; data: any }) => signalApi.updateConfig(id, data),
    onSuccess: () => {
      message.success('配置已更新');
      setEditingConfig(null);
      setCreateOpen(false);
      form.resetFields();
      queryClient.invalidateQueries({ queryKey: ['signal-configs'] });
    },
    onError: () => message.error('更新失败'),
  });

  const deleteMutation = useMutation({
    mutationFn: (id: number) => signalApi.deleteConfig(id),
    onSuccess: () => {
      message.success('已删除');
      queryClient.invalidateQueries({ queryKey: ['signal-configs'] });
    },
  });

  const testMutation = useMutation({
    mutationFn: (id: number) => signalApi.testPush(id),
    onSuccess: () => {
      message.success('测试推送已发送');
      queryClient.invalidateQueries({ queryKey: ['signal-logs'] });
    },
    onError: () => message.error('测试推送失败'),
  });

  const toggleMutation = useMutation({
    mutationFn: ({ id, enabled }: { id: number; enabled: boolean }) =>
      signalApi.updateConfig(id, { enabled }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['signal-configs'] });
    },
  });

  const handleOpenCreate = () => {
    setEditingConfig(null);
    form.resetFields();
    setCreateOpen(true);
  };

  const handleEdit = (record: any) => {
    setEditingConfig(record);
    form.setFieldsValue({
      name: record.name,
      channel: record.channel,
      webhook_url: record.webhook_url,
      email: record.email,
      send_key: record.send_key,
      enabled: record.enabled ?? true,
    });
    setCreateOpen(true);
  };

  const handleSubmit = (values: any) => {
    const payload: any = {
      name: values.name,
      channel: values.channel,
      enabled: values.enabled ?? true,
    };
    if (values.channel === 'wechat') payload.webhook_url = values.webhook_url;
    if (values.channel === 'email') payload.email = values.email;
    if (values.channel === 'serverchan') payload.send_key = values.send_key;

    if (editingConfig) {
      updateMutation.mutate({ id: editingConfig.id, data: payload });
    } else {
      createMutation.mutate(payload);
    }
  };

  const configColumns = [
    { title: '名称', dataIndex: 'name', key: 'name', ellipsis: true },
    {
      title: '渠道',
      dataIndex: 'channel',
      key: 'channel',
      width: 120,
      render: (v: string) => {
        const c = channelConfig[v] || { label: v, color: 'default', icon: null };
        return (
          <Tag icon={c.icon} color={c.color}>
            {c.label}
          </Tag>
        );
      },
    },
    {
      title: '状态',
      dataIndex: 'enabled',
      key: 'enabled',
      width: 100,
      render: (v: boolean, record: any) => (
        <Switch
          size="small"
          checked={v}
          onChange={(checked) => toggleMutation.mutate({ id: record.id, enabled: checked })}
        />
      ),
    },
    {
      title: '操作',
      key: 'actions',
      width: 220,
      render: (_: any, record: any) => (
        <Space>
          <Tooltip title="测试推送">
            <Button
              type="link"
              size="small"
              icon={<SendOutlined />}
              loading={testMutation.isPending}
              onClick={() => testMutation.mutate(record.id)}
            >
              测试
            </Button>
          </Tooltip>
          <Button
            type="link"
            size="small"
            icon={<EditOutlined />}
            onClick={() => handleEdit(record)}
          >
            编辑
          </Button>
          <Popconfirm title="确认删除该配置？" onConfirm={() => deleteMutation.mutate(record.id)}>
            <Button type="link" size="small" danger icon={<DeleteOutlined />}>
              删除
            </Button>
          </Popconfirm>
        </Space>
      ),
    },
  ];

  const logColumns = [
    {
      title: '时间',
      dataIndex: 'created_at',
      key: 'created_at',
      width: 170,
      ellipsis: true,
    },
    {
      title: '类型',
      dataIndex: 'type',
      key: 'type',
      width: 100,
      render: (v: string) => {
        const map: Record<string, { color: string; text: string }> = {
          signal: { color: 'blue', text: '信号推送' },
          test: { color: 'purple', text: '测试' },
          rebalance: { color: 'cyan', text: '调仓通知' },
          alert: { color: 'orange', text: '预警' },
        };
        const s = map[v] || { color: 'default', text: v || '-' };
        return <Tag color={s.color}>{s.text}</Tag>;
      },
    },
    {
      title: '渠道',
      dataIndex: 'channel',
      key: 'channel',
      width: 110,
      render: (v: string) => {
        const c = channelConfig[v] || { label: v, color: 'default', icon: null };
        return (
          <Tag icon={c.icon} color={c.color}>
            {c.label}
          </Tag>
        );
      },
    },
    {
      title: '状态',
      dataIndex: 'status',
      key: 'status',
      width: 80,
      render: (v: string) =>
        v === 'success' ? (
          <Badge status="success" text="成功" />
        ) : (
          <Badge status="error" text="失败" />
        ),
    },
    {
      title: '内容',
      dataIndex: 'content',
      key: 'content',
      ellipsis: true,
      render: (v: string) => (
        <Tooltip title={v}>
          <Text ellipsis style={{ maxWidth: 300 }}>
            {v || '-'}
          </Text>
        </Tooltip>
      ),
    },
  ];

  const expandedRowRender = (record: any) => (
    <Card size="small" style={{ background: '#1a1a2e' }}>
      <Paragraph style={{ whiteSpace: 'pre-wrap', margin: 0, color: '#ccc' }}>
        {record.content || '无内容'}
      </Paragraph>
      {record.error && (
        <Paragraph type="danger" style={{ marginTop: 8, marginBottom: 0 }}>
          错误信息：{record.error}
        </Paragraph>
      )}
    </Card>
  );

  return (
    <div>
      <Row justify="space-between" align="middle" style={{ marginBottom: 20 }}>
        <Col>
          <Title level={4} style={{ margin: 0 }}>信号推送</Title>
        </Col>
        <Col>
          <Space>
            <Button
              icon={<ReloadOutlined />}
              onClick={() => {
                queryClient.invalidateQueries({ queryKey: ['signal-configs'] });
                queryClient.invalidateQueries({ queryKey: ['signal-logs'] });
              }}
            >
              刷新
            </Button>
            <Button type="primary" icon={<PlusOutlined />} onClick={handleOpenCreate}>
              新建推送配置
            </Button>
          </Space>
        </Col>
      </Row>

      <Row gutter={[16, 16]}>
        <Col span={24}>
          <Card title="推送配置">
            <Table
              columns={configColumns}
              dataSource={configs}
              rowKey="id"
              loading={configsLoading}
              pagination={false}
              size="middle"
            />
          </Card>
        </Col>
      </Row>

      <Row gutter={[16, 16]} style={{ marginTop: 24 }}>
        <Col span={24}>
          <Card>
            <Tabs
              defaultActiveKey="all"
              items={[
                {
                  key: 'all',
                  label: '全部日志',
                  children: (
                    <Table
                      columns={logColumns}
                      dataSource={logs}
                      rowKey={(r: any) => r.id || `${r.created_at}-${r.channel}`}
                      loading={logsLoading}
                      pagination={{ pageSize: 15, showSizeChanger: true }}
                      size="small"
                      expandable={{ expandedRowRender }}
                      scroll={{ x: 700 }}
                    />
                  ),
                },
                {
                  key: 'success',
                  label: (
                    <span>
                      <CheckCircleOutlined style={{ color: '#52c41a', marginRight: 4 }} />
                      成功
                    </span>
                  ),
                  children: (
                    <Table
                      columns={logColumns}
                      dataSource={logs.filter((l: any) => l.status === 'success')}
                      rowKey={(r: any) => r.id || `${r.created_at}-${r.channel}-s`}
                      pagination={{ pageSize: 15 }}
                      size="small"
                      expandable={{ expandedRowRender }}
                      scroll={{ x: 700 }}
                    />
                  ),
                },
                {
                  key: 'failed',
                  label: (
                    <span>
                      <CloseCircleOutlined style={{ color: '#ff4d4f', marginRight: 4 }} />
                      失败
                    </span>
                  ),
                  children: (
                    <Table
                      columns={logColumns}
                      dataSource={logs.filter((l: any) => l.status === 'failed')}
                      rowKey={(r: any) => r.id || `${r.created_at}-${r.channel}-f`}
                      pagination={{ pageSize: 15 }}
                      size="small"
                      expandable={{ expandedRowRender }}
                      scroll={{ x: 700 }}
                    />
                  ),
                },
              ]}
            />
          </Card>
        </Col>
      </Row>

      {mounted && <Modal
        title={editingConfig ? '编辑推送配置' : '新建推送配置'}
        open={createOpen}
        onCancel={() => {
          setCreateOpen(false);
          setEditingConfig(null);
          form.resetFields();
        }}
        onOk={() => form.submit()}
        confirmLoading={createMutation.isPending || updateMutation.isPending}
        width={520}
        forceRender
      >
        <Form
          form={form}
          layout="vertical"
          onFinish={handleSubmit}
          initialValues={{ channel: 'wechat', enabled: true }}
        >
          <Form.Item name="channel" label="推送渠道" rules={[{ required: true }]}>
            <Select>
              <Select.Option value="wechat">
                <Space><WechatOutlined />企业微信</Space>
              </Select.Option>
              <Select.Option value="email">
                <Space><MailOutlined />邮件</Space>
              </Select.Option>
              <Select.Option value="serverchan">
                <Space><ApiOutlined />Server酱</Space>
              </Select.Option>
            </Select>
          </Form.Item>

          <Form.Item name="name" label="配置名称" rules={[{ required: true, message: '请输入名称' }]}>
            <Input placeholder="例如：每日选股推送" />
          </Form.Item>

          {selectedChannel === 'wechat' && (
            <Form.Item
              name="webhook_url"
              label="Webhook URL"
              rules={[{ required: true, message: '请输入 Webhook URL' }]}
              extra="企业微信群机器人的 Webhook 地址"
            >
              <Input placeholder="https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=..." />
            </Form.Item>
          )}

          {selectedChannel === 'email' && (
            <Form.Item
              name="email"
              label="邮箱地址"
              rules={[
                { required: true, message: '请输入邮箱' },
                { type: 'email', message: '请输入有效邮箱' },
              ]}
            >
              <Input placeholder="your@email.com" />
            </Form.Item>
          )}

          {selectedChannel === 'serverchan' && (
            <Form.Item
              name="send_key"
              label="SendKey"
              rules={[{ required: true, message: '请输入 SendKey' }]}
              extra={
                <span>
                  从{' '}
                  <a href="https://sct.ftqq.com/" target="_blank" rel="noreferrer">
                    sct.ftqq.com
                  </a>{' '}
                  获取
                </span>
              }
            >
              <Input.Password placeholder="SCT..." />
            </Form.Item>
          )}

          <Form.Item name="enabled" label="是否启用" valuePropName="checked">
            <Switch />
          </Form.Item>
        </Form>
      </Modal>}
    </div>
  );
}
