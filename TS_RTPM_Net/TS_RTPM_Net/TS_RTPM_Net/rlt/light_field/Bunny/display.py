import matplotlib.pyplot as plt
import torch

# fig = plt.figure(figsize=(10, 5))
fig = plt.figure(figsize=(10, 5))

rltdir = ''

pre1 = 'TS_RTPM_Net_plus_R=4_J=10000_D=2_L=2_T=2_performance_metrics.dat'
pre2 = 'TS_RTPM_star_R=4_J=10000_D=2_L=2_T=2_performance_metrics.dat'
pre3 = 'TS_RTPM_Net_GI_R=4_J=10000_D=2_L=2_T=2_performance_metrics.dat'
pre4 = 'TS_RTPM_Net_GII_R=4_J=10000_D=2_L=2_T=2_performance_metrics.dat'

num_epochs = torch.arange(1, 52)
MSE1, NMSE1, PSNR1, SSIM1 = torch.load(rltdir + pre1)   # ts-rtpm + learned S1, S2, S3
MSE2, NMSE2, PSNR2, SSIM2 = torch.load(rltdir + pre2)  # ts-rtpm + learned S1, S2, S3, U, V, W
MSE3, NMSE3, PSNR3, SSIM3 = torch.load(rltdir + pre3)  # ts-rtpm + learned S1, S2, S3, U, V, W + g 1
MSE4, NMSE4, PSNR4, SSIM4 = torch.load(rltdir + pre4)  # ts-rptm + learned S1, S2, S3, U, V, W + g 2


font = {'family': 'Times New Roman',
        'weight': 'normal',
        'size': 8,
        }

ax1 = fig.add_subplot(2, 2, 1)

plot0 = plt.scatter(0, MSE1[0], color='orange', marker='o', label="TS-RTPM")
# plot0, = plt.plot(num_epochs, MSE1[0].repeat(51), color='green', linewidth=1, linestyle='--', label="TS-RTPM")
plot1, = plt.plot(num_epochs, MSE1[1:], color='green', linewidth=1, linestyle="-", label='Line 2')
plot2, = plt.plot(num_epochs, MSE2[1:], color='blue', linewidth=1, linestyle="-", label='Line 3')
plot3, = plt.plot(num_epochs, MSE3[1:], color='purple', linewidth=1, linestyle="-", label='Line 4')
plot4, = plt.plot(num_epochs, MSE4[1:], color='black', linewidth=1, linestyle="-", label='Line 5')
# plot5, = plt.plot(num_epochs, MSE5.repeat(51), color='black', linewidth=1, linestyle='--', label="RTPM")


plt.tick_params(labelsize=6)
plt.xlabel('epochs', font)
plt.ylabel('MSE', font)
plt.axis([-1, 51, 0.015, 0.0265])

plt.legend([plot0, plot1, plot2, plot3, plot4], ["TS-RTPM", "TS-RTPM-Ne${\mathregular{t^{+/-}}}$", "TS-RTPM-Ne${\mathregular{t^*}}$", "TS-RTPM-Net + GI", "TS-RTPM-Net + GII"], numpoints=1, loc='best', prop=font)

# NMSE
ax2 = fig.add_subplot(2, 2, 2)

plot0 = plt.scatter(0, NMSE1[0], color='orange', marker='o', label="TS-RTPM")
plot1, = plt.plot(num_epochs, NMSE1[1:], color='cyan', linewidth=1, linestyle="-", label='Line 2')
plot2, = plt.plot(num_epochs, NMSE2[1:], color='blue', linewidth=1, linestyle="-", label='Line 3')
plot3, = plt.plot(num_epochs, NMSE3[1:], color='red', linewidth=1, linestyle="-", label='Line 4')
plot4, = plt.plot(num_epochs, NMSE4[1:], color='black', linewidth=1, linestyle="-", label='Line 5')
# plot5, = plt.plot(num_epochs, NMSE5.repeat(51), color='black', linewidth=1, linestyle="--", label='Line 5')

plt.tick_params(labelsize=6)
plt.xlabel('epochs', font)
plt.ylabel('NMSE', font)
plt.axis([-1, 51, 0.08, 0.145])

plt.legend([plot0, plot1, plot2, plot3, plot4], ["TS-RTPM", "TS-RTPM-Ne${\mathregular{t^{+/-}}}$", "TS-RTPM-Ne${\mathregular{t^*}}$", "TS-RTPM-Net + GI", "TS-RTPM-Net + GII"], numpoints=1, loc='best', prop=font)


# PSNR
ax3 = fig.add_subplot(2, 2, 3)

plot0 = plt.scatter(0, PSNR1[0], color='orange', marker='o', label="TS-RTPM")
plot1, = plt.plot(num_epochs, PSNR1[1:], color='cyan', linewidth=1, linestyle="-", label='Line 2')
plot2, = plt.plot(num_epochs, PSNR2[1:], color='blue', linewidth=1, linestyle="-", label='Line 3')
plot3, = plt.plot(num_epochs, PSNR3[1:], color='red', linewidth=1, linestyle="-", label='Line 4')
plot4, = plt.plot(num_epochs, PSNR4[1:], color='black', linewidth=1, linestyle="-", label='Line 5')
# plot5, = plt.plot(num_epochs, PSNR5.repeat(51), color='black', linewidth=1, linestyle="--", label='Line 5')

plt.tick_params(labelsize=6)
plt.xlabel('epochs', font)
plt.ylabel('PSNR', font)
plt.axis([-1, 51, 15.6, 18])

plt.legend([plot0, plot1, plot2, plot3, plot4], ["TS-RTPM", "TS-RTPM-Ne${\mathregular{t^{+/-}}}$", "TS-RTPM-Ne${\mathregular{t^*}}$", "TS-RTPM-Net + GI", "TS-RTPM-Net + GII"], numpoints=1, loc='best', prop=font)

# SSIM
ax4 = fig.add_subplot(2, 2, 4)

plot0 = plt.scatter(0, SSIM1[0], color='orange', marker='o', label="TS-RTPM")
plot1, = plt.plot(num_epochs, SSIM1[1:], color='cyan', linewidth=1, linestyle="-", label='Line 2')
plot2, = plt.plot(num_epochs, SSIM2[1:], color='blue', linewidth=1, linestyle="-", label='Line 3')
plot3, = plt.plot(num_epochs, SSIM3[1:], color='red', linewidth=1, linestyle="-", label='Line 4')
plot4, = plt.plot(num_epochs, SSIM4[1:], color='black', linewidth=1, linestyle="-", label='Line 5')
# plot5, = plt.plot(num_epochs, SSIM5.repeat(51), color='black', linewidth=1, linestyle="--", label='Line 5')

plt.tick_params(labelsize=6)
plt.xlabel('epochs', font)
plt.ylabel('SSIM', font)
plt.axis([-1, 51, 0.2, 0.275])

plt.legend([plot0, plot1, plot2, plot3, plot4], ["TS-RTPM", "TS-RTPM-Ne${\mathregular{t^{+/-}}}$", "TS-RTPM-Ne${\mathregular{t^*}}$", "TS-RTPM-Net + GI", "TS-RTPM-Net + GII"], numpoints=1, loc='best', prop=font)


plt.show()

# T_approx0 = torch.load('rlt/light_field_T_approx_0')
# T_approx599 = torch.load('rlt/light_field_T_approx_599')
#
# cv2.imshow('', np.uint8(T_approx0[:, :, 0].cpu() * 255))
# cv2.waitKey()
#
# cv2.imshow('', np.uint8(T_approx599[:, :, 0].cpu() * 255))
# cv2.waitKey()
