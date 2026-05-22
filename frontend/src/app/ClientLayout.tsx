'use client';

import '@ant-design/v5-patch-for-react-19';
import React, { useState } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { App, ConfigProvider, Layout, Menu, theme } from 'antd';
import {
  DashboardOutlined,
  DatabaseOutlined,
  ExperimentOutlined,
  RobotOutlined,
  LineChartOutlined,
  SwapOutlined,
  BellOutlined,
} from '@ant-design/icons';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import zhCN from 'antd/locale/zh_CN';

const { Header, Sider, Content } = Layout;

const queryClient = new QueryClient({
  defaultOptions: { queries: { refetchOnWindowFocus: false, retry: 1 } },
});

const menuItems = [
  { key: '/', icon: <DashboardOutlined />, label: <Link href="/">Dashboard</Link> },
  { key: '/data', icon: <DatabaseOutlined />, label: <Link href="/data">数据管理</Link> },
  { key: '/factors', icon: <ExperimentOutlined />, label: <Link href="/factors">因子分析</Link> },
  { key: '/models', icon: <RobotOutlined />, label: <Link href="/models">模型训练</Link> },
  { key: '/backtest', icon: <LineChartOutlined />, label: <Link href="/backtest">策略回测</Link> },
  { key: '/trading', icon: <SwapOutlined />, label: <Link href="/trading">模拟交易</Link> },
  { key: '/signals', icon: <BellOutlined />, label: <Link href="/signals">信号推送</Link> },
];

export default function ClientLayout({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [collapsed, setCollapsed] = useState(false);

  const selectedKey = '/' + (pathname.split('/')[1] || '');

  return (
    <QueryClientProvider client={queryClient}>
      <ConfigProvider
        locale={zhCN}
        theme={{
          algorithm: theme.darkAlgorithm,
          token: {
            colorPrimary: '#1677ff',
            borderRadius: 8,
          },
        }}
      >
        <App>
          <Layout style={{ minHeight: '100vh' }}>
            <Sider
              collapsible
              collapsed={collapsed}
              onCollapse={setCollapsed}
              style={{
                overflow: 'auto',
                height: '100vh',
                position: 'fixed',
                left: 0,
                top: 0,
                bottom: 0,
                zIndex: 10,
              }}
            >
              <div
                style={{
                  height: 48,
                  margin: 16,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  color: '#fff',
                  fontWeight: 700,
                  fontSize: collapsed ? 14 : 16,
                  whiteSpace: 'nowrap',
                  overflow: 'hidden',
                }}
              >
                {collapsed ? 'QS' : 'Quant Stock'}
              </div>
              <Menu
                theme="dark"
                mode="inline"
                selectedKeys={[selectedKey]}
                items={menuItems}
              />
            </Sider>
            <Layout style={{ marginLeft: collapsed ? 80 : 200, transition: 'margin-left 0.2s' }}>
              <Header
                style={{
                  padding: '0 24px',
                  background: '#141414',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  borderBottom: '1px solid #303030',
                }}
              >
                <span style={{ color: '#fff', fontSize: 18, fontWeight: 600 }}>
                  A 股量化选股平台
                </span>
              </Header>
              <Content style={{ margin: 24, minHeight: 280 }}>{children}</Content>
            </Layout>
          </Layout>
        </App>
      </ConfigProvider>
    </QueryClientProvider>
  );
}
