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
  InputNumber,
  Space,
  Statistic,
  Typography,
  Spin,
  Popconfirm,
  App,
  Badge,
} from 'antd';
import {
  PlusOutlined,
  WalletOutlined,
  FundOutlined,
  SwapOutlined,
  PauseCircleOutlined,
  PlayCircleOutlined,
  ReloadOutlined,
} from '@ant-design/icons';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import ReactECharts from 'echarts-for-react';
import { tradingApi, modelApi } from '@/services/api';

const { Title, Text } = Typography;

export default function TradingPage() {
  const { message } = App.useApp();
  const queryClient = useQueryClient();
  const [createOpen, setCreateOpen] = useState(false);
  const [activeAccountId, setActiveAccountId] = useState<number | null>(null);
  const [form] = Form.useForm();
  const [mounted, setMounted] = useState(false);
  useEffect(() => { setMounted(true); }, []);

  const { data: accountsData, isLoading: accountsLoading } = useQuery({
    queryKey: ['trading-accounts'],
    queryFn: tradingApi.getAccounts,
  });

  const { data: modelsData } = useQuery({
    queryKey: ['models-list'],
    queryFn: () => modelApi.getModels(),
  });

  const accounts = (accountsData as any)?.data || [];
  const models = (modelsData as any)?.data?.items || (modelsData as any)?.data || [];

  const { data: detailData, isLoading: detailLoading } = useQuery({
    queryKey: ['trading-detail', activeAccountId],
    queryFn: () => tradingApi.getAccountDetail(activeAccountId!),
    enabled: !!activeAccountId,
  });

  const { data: positionsData } = useQuery({
    queryKey: ['trading-positions', activeAccountId],
    queryFn: () => tradingApi.getPositions(activeAccountId!),
    enabled: !!activeAccountId,
  });

  const { data: ordersData } = useQuery({
    queryKey: ['trading-orders', activeAccountId],
    queryFn: () => tradingApi.getOrders(activeAccountId!, { limit: 50 }),
    enabled: !!activeAccountId,
  });

  const { data: navData } = useQuery({
    queryKey: ['trading-nav', activeAccountId],
    queryFn: () => tradingApi.getNav(activeAccountId!),
    enabled: !!activeAccountId,
  });

  const accountDetail = (detailData as any)?.data;
  const positions = (positionsData as any)?.data || [];
  const orders = (ordersData as any)?.data?.items || [];
  const navList = (navData as any)?.data || [];

  const createMutation = useMutation({
    mutationFn: (values: any) => tradingApi.createAccount(values),
    onSuccess: () => {
      message.success('账户创建成功');
      setCreateOpen(false);
      form.resetFields();
      queryClient.invalidateQueries({ queryKey: ['trading-accounts'] });
    },
    onError: () => message.error('创建失败'),
  });

  const rebalanceMutation = useMutation({
    mutationFn: (id: number) => tradingApi.rebalance(id),
    onSuccess: () => {
      message.success('调仓指令已发送');
      queryClient.invalidateQueries({ queryKey: ['trading-orders', activeAccountId] });
      queryClient.invalidateQueries({ queryKey: ['trading-positions', activeAccountId] });
    },
    onError: () => message.error('调仓失败'),
  });

  const toggleMutation = useMutation({
    mutationFn: ({ id, is_active }: { id: number; is_active: boolean }) =>
      tradingApi.updateAccount(id, { is_active }),
    onSuccess: () => {
      message.success('操作成功');
      queryClient.invalidateQueries({ queryKey: ['trading-accounts'] });
      queryClient.invalidateQueries({ queryKey: ['trading-detail', activeAccountId] });
    },
  });

  const handleCreate = (values: any) => {
    createMutation.mutate(values);
  };

  const navChartOption = {
    tooltip: { trigger: 'axis' as const, axisPointer: { type: 'cross' as const } },
    grid: { left: 60, right: 30, top: 20, bottom: 30 },
    xAxis: {
      type: 'category' as const,
      data: navList.map((n: any) => n.date || n.trade_date),
      axisLabel: { color: '#999' },
    },
    yAxis: {
      type: 'value' as const,
      scale: true,
      axisLabel: { color: '#999' },
      splitLine: { lineStyle: { color: '#303030' } },
    },
    series: [
      {
        name: '账户净值',
        type: 'line',
        data: navList.map((n: any) => n.nav || n.total_asset),
        smooth: true,
        showSymbol: false,
        lineStyle: { width: 2, color: '#1677ff' },
        areaStyle: {
          opacity: 0.15,
          color: {
            type: 'linear',
            x: 0, y: 0, x2: 0, y2: 1,
            colorStops: [
              { offset: 0, color: '#1677ff' },
              { offset: 1, color: 'transparent' },
            ],
          },
        },
      },
    ],
  };

  const positionColumns = [
    { title: '代码', dataIndex: 'ts_code', key: 'ts_code', width: 100 },
    { title: '名称', dataIndex: 'stock_name', key: 'stock_name', width: 80 },
    {
      title: '持仓量',
      dataIndex: 'volume',
      key: 'volume',
      width: 80,
      render: (v: number) => v?.toLocaleString(),
    },
    {
      title: '成本价',
      dataIndex: 'cost_price',
      key: 'cost_price',
      width: 80,
      render: (v: number) => v?.toFixed(2),
    },
    {
      title: '现价',
      dataIndex: 'current_price',
      key: 'current_price',
      width: 80,
      render: (v: number) => v?.toFixed(2),
    },
    {
      title: '盈亏',
      dataIndex: 'pnl',
      key: 'pnl',
      width: 100,
      render: (v: number) => (
        <span style={{ color: (v || 0) >= 0 ? '#cf1322' : '#3f8600', fontWeight: 600 }}>
          {v != null ? v.toLocaleString('zh-CN', { minimumFractionDigits: 2 }) : '-'}
        </span>
      ),
    },
    {
      title: '权重',
      dataIndex: 'weight',
      key: 'weight',
      width: 80,
      render: (v: number) => (v != null ? `${(v * 100).toFixed(1)}%` : '-'),
    },
  ];

  const orderColumns = [
    { title: '时间', dataIndex: 'created_at', key: 'created_at', width: 160, ellipsis: true },
    { title: '代码', dataIndex: 'ts_code', key: 'ts_code', width: 100 },
    { title: '名称', dataIndex: 'stock_name', key: 'stock_name', width: 80 },
    {
      title: '方向',
      dataIndex: 'direction',
      key: 'direction',
      width: 60,
      render: (v: string) => (
        <Tag color={v === 'buy' ? 'red' : 'green'}>{v === 'buy' ? '买入' : '卖出'}</Tag>
      ),
    },
    { title: '数量', dataIndex: 'volume', key: 'volume', width: 80 },
    {
      title: '成交价',
      dataIndex: 'price',
      key: 'price',
      width: 80,
      render: (v: number) => v?.toFixed(2),
    },
    {
      title: '状态',
      dataIndex: 'status',
      key: 'status',
      width: 80,
      render: (v: string) => {
        const map: Record<string, { color: string; text: string }> = {
          filled: { color: 'success', text: '已成交' },
          pending: { color: 'processing', text: '待成交' },
          cancelled: { color: 'default', text: '已取消' },
          failed: { color: 'error', text: '失败' },
        };
        const s = map[v] || { color: 'default', text: v };
        return <Tag color={s.color}>{s.text}</Tag>;
      },
    },
  ];

  const activeAccount = accounts.find((a: any) => a.id === activeAccountId);

  return (
    <div>
      <Row justify="space-between" align="middle" style={{ marginBottom: 20 }}>
        <Col>
          <Title level={4} style={{ margin: 0 }}>模拟交易</Title>
        </Col>
        <Col>
          <Space>
            <Button
              icon={<ReloadOutlined />}
              onClick={() => queryClient.invalidateQueries({ queryKey: ['trading-accounts'] })}
            >
              刷新
            </Button>
            <Button type="primary" icon={<PlusOutlined />} onClick={() => setCreateOpen(true)}>
              新建账户
            </Button>
          </Space>
        </Col>
      </Row>

      <Row gutter={[16, 16]}>
        {accountsLoading ? (
          <Col span={24}><Spin style={{ display: 'block', textAlign: 'center', padding: 60 }} /></Col>
        ) : accounts.length === 0 ? (
          <Col span={24}>
            <Card>
              <div style={{ textAlign: 'center', padding: 60, color: '#666' }}>
                暂无交易账户，点击上方按钮新建
              </div>
            </Card>
          </Col>
        ) : (
          accounts.map((acc: any) => (
            <Col xs={24} sm={12} lg={8} xl={6} key={acc.id}>
              <Card
                hoverable
                onClick={() => setActiveAccountId(acc.id)}
                style={{
                  borderColor: activeAccountId === acc.id ? '#1677ff' : undefined,
                  borderWidth: activeAccountId === acc.id ? 2 : 1,
                  cursor: 'pointer',
                }}
              >
                <Row justify="space-between" align="middle">
                  <Col>
                    <Space>
                      <Badge
                        status={acc.is_active ? 'success' : 'default'}
                      />
                      <Text strong style={{ fontSize: 15 }}>{acc.name}</Text>
                    </Space>
                  </Col>
                  <Col>
                    <Tag color={acc.is_active ? 'green' : 'default'}>
                      {acc.is_active ? '运行中' : '已停止'}
                    </Tag>
                  </Col>
                </Row>
                <Row gutter={16} style={{ marginTop: 16 }}>
                  <Col span={12}>
                    <Statistic
                      title="总资产"
                      value={acc.total_assets || acc.initial_cash}
                      precision={0}
                      prefix="¥"
                      valueStyle={{ fontSize: 16 }}
                    />
                  </Col>
                  <Col span={12}>
                    <Statistic
                      title="累计收益"
                      value={acc.total_pnl_pct || 0}
                      precision={2}
                      suffix="%"
                      valueStyle={{
                        fontSize: 16,
                        color: (acc.total_pnl_pct || 0) >= 0 ? '#cf1322' : '#3f8600',
                      }}
                    />
                  </Col>
                </Row>
              </Card>
            </Col>
          ))
        )}
      </Row>

      {activeAccountId && (
        <Spin spinning={detailLoading}>
          <Row gutter={[16, 16]} style={{ marginTop: 24 }}>
            <Col span={24}>
              <Row justify="space-between" align="middle">
                <Col>
                  <Title level={5} style={{ margin: 0 }}>
                    账户详情 - {accountDetail?.name || activeAccount?.name || ''}
                  </Title>
                </Col>
                <Col>
                  <Space>
                    <Popconfirm
                      title="确认手动调仓？"
                      onConfirm={() => rebalanceMutation.mutate(activeAccountId)}
                    >
                      <Button
                        icon={<SwapOutlined />}
                        loading={rebalanceMutation.isPending}
                      >
                        手动调仓
                      </Button>
                    </Popconfirm>
                    {(accountDetail?.is_active ?? activeAccount?.is_active) ? (
                      <Popconfirm
                        title="确认暂停账户？"
                        onConfirm={() => toggleMutation.mutate({ id: activeAccountId, is_active: false })}
                      >
                        <Button icon={<PauseCircleOutlined />} danger>暂停</Button>
                      </Popconfirm>
                    ) : (
                      <Popconfirm
                        title="确认启动账户？"
                        onConfirm={() => toggleMutation.mutate({ id: activeAccountId, is_active: true })}
                      >
                        <Button icon={<PlayCircleOutlined />} type="primary">启动</Button>
                      </Popconfirm>
                    )}
                  </Space>
                </Col>
              </Row>
            </Col>
          </Row>

          <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
            <Col xs={24} sm={12} md={6}>
              <Card>
                <Statistic
                  title="总资产"
                  value={accountDetail?.total_assets || accountDetail?.initial_cash || 0}
                  precision={2}
                  prefix={<WalletOutlined style={{ marginRight: 4 }} />}
                  valueStyle={{ color: '#1677ff' }}
                />
              </Card>
            </Col>
            <Col xs={24} sm={12} md={6}>
              <Card>
                <Statistic
                  title="可用资金"
                  value={accountDetail?.current_cash || 0}
                  precision={2}
                  prefix="¥"
                />
              </Card>
            </Col>
            <Col xs={24} sm={12} md={6}>
              <Card>
                <Statistic
                  title="总盈亏"
                  value={accountDetail?.total_pnl || 0}
                  precision={2}
                  prefix="¥"
                  valueStyle={{
                    color: (accountDetail?.total_pnl || 0) >= 0 ? '#cf1322' : '#3f8600',
                  }}
                />
              </Card>
            </Col>
            <Col xs={24} sm={12} md={6}>
              <Card>
                <Statistic
                  title="累计收益率"
                  value={accountDetail?.total_pnl_pct || 0}
                  precision={2}
                  suffix="%"
                  valueStyle={{
                    color: (accountDetail?.total_pnl_pct || 0) >= 0 ? '#cf1322' : '#3f8600',
                  }}
                />
              </Card>
            </Col>
          </Row>

          <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
            <Col span={24}>
              <Card title="净值曲线">
                {navList.length > 0 ? (
                  <ReactECharts option={navChartOption} style={{ height: 320 }} />
                ) : (
                  <div style={{ textAlign: 'center', padding: 40, color: '#666' }}>暂无净值数据</div>
                )}
              </Card>
            </Col>
          </Row>

          <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
            <Col span={24}>
              <Card title={<Space><FundOutlined />当前持仓</Space>}>
                <Table
                  columns={positionColumns}
                  dataSource={positions}
                  rowKey="ts_code"
                  pagination={false}
                  size="small"
                  scroll={{ x: 600 }}
                />
              </Card>
            </Col>
          </Row>

          <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
            <Col span={24}>
              <Card title="最近交易记录">
                <Table
                  columns={orderColumns}
                  dataSource={orders}
                  rowKey={(r: any) => `${r.id || r.created_at}-${r.ts_code}`}
                  pagination={{ pageSize: 15, showSizeChanger: true }}
                  size="small"
                  scroll={{ x: 700 }}
                />
              </Card>
            </Col>
          </Row>
        </Spin>
      )}

      {mounted && <Modal
        title="新建交易账户"
        open={createOpen}
        onCancel={() => { setCreateOpen(false); form.resetFields(); }}
        onOk={() => form.submit()}
        confirmLoading={createMutation.isPending}
        width={520}
        forceRender
      >
        <Form
          form={form}
          layout="vertical"
          onFinish={handleCreate}
          initialValues={{
            initial_cash: 1000000,
            top_k: 20,
            max_weight: 0.1,
          }}
        >
          <Form.Item name="name" label="账户名称" rules={[{ required: true, message: '请输入' }]}>
            <Input placeholder="例如：LightGBM实盘模拟" />
          </Form.Item>
          <Form.Item name="model_id" label="关联模型" rules={[{ required: true, message: '请选择' }]}>
            <Select placeholder="选择模型">
              {models.map((m: any) => (
                <Select.Option key={m.id} value={m.id}>
                  {m.name || `模型 #${m.id}`}
                </Select.Option>
              ))}
            </Select>
          </Form.Item>
          <Row gutter={16}>
            <Col span={8}>
              <Form.Item name="initial_cash" label="初始资金">
                <InputNumber
                  min={10000}
                  step={100000}
                  style={{ width: '100%' }}
                  formatter={(v) => `¥ ${v}`.replace(/\B(?=(\d{3})+(?!\d))/g, ',')}
                  parser={(v) => v!.replace(/¥\s?|(,*)/g, '') as any}
                />
              </Form.Item>
            </Col>
            <Col span={8}>
              <Form.Item name="top_k" label="TopK 数量">
                <InputNumber min={5} max={100} style={{ width: '100%' }} />
              </Form.Item>
            </Col>
            <Col span={8}>
              <Form.Item name="max_weight" label="最大个股权重">
                <InputNumber min={0.01} max={1} step={0.01} style={{ width: '100%' }} />
              </Form.Item>
            </Col>
          </Row>
        </Form>
      </Modal>}
    </div>
  );
}
