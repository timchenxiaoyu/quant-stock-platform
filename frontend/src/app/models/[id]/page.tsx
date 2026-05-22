'use client';

import React, { useState } from 'react';
import { useParams, useRouter } from 'next/navigation';
import {
  App, Card, Button, Table, Tag, Space, Row, Col, Statistic, Descriptions, Spin, DatePicker,
} from 'antd';
import { ArrowLeftOutlined, RocketOutlined, CheckCircleOutlined } from '@ant-design/icons';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { modelApi, dataApi } from '@/services/api';
import dayjs from 'dayjs';

const MODEL_TYPE_TAG: Record<string, { color: string; label: string }> = {
  tsgru_lgb: { color: 'purple', label: 'TSGRU+LGB' },
  lightgbm: { color: 'blue', label: 'LightGBM' },
  xgboost: { color: 'cyan', label: 'XGBoost' },
  catboost: { color: 'geekblue', label: 'CatBoost' },
  mlp: { color: 'orange', label: 'MLP' },
  lstm: { color: 'magenta', label: 'LSTM' },
  gru: { color: 'volcano', label: 'GRU' },
  transformer: { color: 'gold', label: 'Transformer' },
  alstm: { color: 'lime', label: 'ALSTM' },
  localformer: { color: 'green', label: 'Localformer' },
  tra: { color: 'red', label: 'TRA' },
  tsgru: { color: 'purple', label: 'TSGRU' },
};

const HEALTH_TAG: Record<string, { color: string; label: string }> = {
  healthy: { color: 'green', label: '健康' },
  degrading: { color: 'orange', label: '衰退中' },
  stale: { color: 'red', label: '已失效' },
};

export default function ModelDetailPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const { message } = App.useApp();
  const queryClient = useQueryClient();
  const modelId = Number(id);
  const [predDate, setPredDate] = useState<string | undefined>(undefined);

  const { data: syncStatus } = useQuery({
    queryKey: ['sync-status'],
    queryFn: dataApi.getSyncStatus,
  });

  const lastSyncDate = (syncStatus as any)?.data?.last_sync_date;
  const dataStartDate = (syncStatus as any)?.data?.data_start_date;

  const { data: modelData, isLoading: modelLoading } = useQuery({
    queryKey: ['model-detail', modelId],
    queryFn: () => modelApi.getModelDetail(modelId),
    enabled: !!modelId,
  });

  const { data: predsData, isLoading: predsLoading, refetch: refetchPreds } = useQuery({
    queryKey: ['model-predictions', modelId],
    queryFn: () => modelApi.getPredictions(modelId, { top_n: 50 }),
    enabled: !!modelId,
  });

  const predictMutation = useMutation({
    mutationFn: () => modelApi.triggerPrediction(modelId, predDate),
    onSuccess: () => {
      message.success('预测任务已提交，请稍后刷新查看结果');
      setTimeout(() => {
        refetchPreds();
        queryClient.invalidateQueries({ queryKey: ['model-predictions', modelId] });
      }, 5000);
    },
    onError: () => message.error('预测任务提交失败'),
  });

  const activateMutation = useMutation({
    mutationFn: () => modelApi.activateModel(modelId),
    onSuccess: () => {
      message.success('已设置为活跃模型');
      queryClient.invalidateQueries({ queryKey: ['model-detail', modelId] });
    },
  });

  const model = (modelData as any)?.data;
  const predictions = (predsData as any)?.data?.items || [];
  const predTradeDate = (predsData as any)?.data?.trade_date;

  if (modelLoading) {
    return (
      <div style={{ textAlign: 'center', padding: 100 }}>
        <Spin size="large" />
      </div>
    );
  }

  if (!model) {
    return (
      <Card>
        <div style={{ textAlign: 'center', padding: 40 }}>
          模型不存在
          <br /><br />
          <Button onClick={() => router.push('/models')}>返回列表</Button>
        </div>
      </Card>
    );
  }

  const typeTag = MODEL_TYPE_TAG[model.model_type] || { color: 'default', label: model.model_type };
  const healthTag = HEALTH_TAG[model.health_status] || { color: 'default', label: model.health_status || '-' };

  const predColumns = [
    { title: '排名', dataIndex: 'rank', key: 'rank', width: 60 },
    { title: '代码', dataIndex: 'ts_code', key: 'ts_code', width: 100 },
    { title: '名称', dataIndex: 'stock_name', key: 'stock_name', width: 100 },
    {
      title: '评分', dataIndex: 'score', key: 'score', width: 120,
      render: (v: number) => <span style={{ color: '#1677ff', fontWeight: 600 }}>{v?.toFixed(4)}</span>,
    },
    { title: '行业', dataIndex: 'industry', key: 'industry', render: (v: string) => <Tag>{v || '-'}</Tag> },
    {
      title: '预测日股价', dataIndex: 'pred_close', key: 'pred_close', width: 110,
      render: (v: number) => v != null ? `¥${v.toFixed(2)}` : '-',
    },
    {
      title: '最新股价', dataIndex: 'latest_close', key: 'latest_close', width: 100,
      render: (v: number) => v != null ? `¥${v.toFixed(2)}` : '-',
    },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <Card
        title={
          <Space>
            <Button icon={<ArrowLeftOutlined />} type="text" onClick={() => router.push('/models')} />
            <span>{model.name}</span>
            <Tag color={typeTag.color}>{typeTag.label}</Tag>
            <Tag color={healthTag.color}>{healthTag.label}</Tag>
            {model.is_active && <Tag color="green">活跃</Tag>}
          </Space>
        }
        extra={
          <Space>
            {!model.is_active && (
              <Button
                icon={<CheckCircleOutlined />}
                onClick={() => activateMutation.mutate()}
                loading={activateMutation.isPending}
              >
                激活模型
              </Button>
            )}
          </Space>
        }
      >
        <Descriptions column={4} size="small" bordered>
          <Descriptions.Item label="数据集">{model.dataset}</Descriptions.Item>
          <Descriptions.Item label="市场">{model.market}</Descriptions.Item>
          <Descriptions.Item label="版本">{model.version}</Descriptions.Item>
          <Descriptions.Item label="流水线">{model.pipeline_type || 'single'}</Descriptions.Item>
          {model.label_expr && (
            <Descriptions.Item label="标签表达式" span={4}>
              <code>{model.label_expr}</code>
            </Descriptions.Item>
          )}
        </Descriptions>

        <Row gutter={16} style={{ marginTop: 20 }}>
          <Col span={4}>
            <Statistic title="IC" value={model.ic?.toFixed(4) || '-'} />
          </Col>
          <Col span={4}>
            <Statistic title="ICIR" value={model.icir?.toFixed(4) || '-'} />
          </Col>
          <Col span={4}>
            <Statistic title="Rank IC" value={model.rank_ic?.toFixed(4) || '-'} />
          </Col>
          <Col span={4}>
            <Statistic title="Rank ICIR" value={model.rank_icir?.toFixed(4) || '-'} />
          </Col>
          <Col span={4}>
            <Statistic title="年化收益" value={model.annualized_return ? `${(model.annualized_return * 100).toFixed(1)}%` : '-'} />
          </Col>
          <Col span={4}>
            <Statistic title="最大回撤" value={model.max_drawdown ? `${(model.max_drawdown * 100).toFixed(1)}%` : '-'} />
          </Col>
        </Row>
      </Card>

      <Card
        title="推荐股票"
        extra={
          <Space>
            <DatePicker
              placeholder={lastSyncDate ? `默认 ${lastSyncDate}` : '预测日期'}
              onChange={(d) => setPredDate(d ? d.format('YYYY-MM-DD') : undefined)}
              allowClear
              disabledDate={(current) => {
                if (!current) return false;
                if (lastSyncDate && current.isAfter(dayjs(lastSyncDate), 'day')) return true;
                if (dataStartDate && current.isBefore(dayjs(dataStartDate), 'day')) return true;
                return false;
              }}
            />
            <Button
              type="primary"
              icon={<RocketOutlined />}
              loading={predictMutation.isPending}
              onClick={() => predictMutation.mutate()}
            >
              生成推荐股票
            </Button>
            <Button onClick={() => refetchPreds()}>刷新</Button>
          </Space>
        }
      >
        {predTradeDate && (
          <div style={{ marginBottom: 12, color: '#888' }}>
            基于 {predTradeDate} 数据预测
          </div>
        )}
        <Table
          columns={predColumns}
          dataSource={predictions}
          rowKey="ts_code"
          size="small"
          loading={predsLoading}
          pagination={{ pageSize: 20 }}
          locale={{ emptyText: '暂无预测数据，点击「生成推荐股票」生成' }}
        />
      </Card>
    </div>
  );
}
