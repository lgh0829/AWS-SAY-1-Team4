import React from 'react';
import PanelReport from './panels/PanelReport';

const PanelReportWrapper = (props: any) => {
  console.log('PanelReportWrapper props:', props);
  const { servicesManager, ...otherProps } = props;
  console.log('ServicesManager in Wrapper:', servicesManager);
  return <PanelReport {...otherProps} servicesManager={servicesManager} />;
};

export default function getPanelModule({ servicesManager }: { servicesManager: any }) {
  console.log('getPanelModule called with servicesManager:', servicesManager);
  
  if (!servicesManager) {
    console.error('ServicesManager is not provided to getPanelModule');
  }

  return [
    {
      name: 'report',
      iconName: 'clipboard',
      iconLabel: 'Report',
      label: 'Report',
      component: (props: any) => <PanelReportWrapper {...props} servicesManager={servicesManager} />
    },
  ];
}