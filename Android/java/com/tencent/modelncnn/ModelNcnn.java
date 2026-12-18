// Tencent is pleased to support the open source community by making ncnn available.
//
// Copyright (C) 2021 THL A29 Limited, a Tencent company. All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.

package com.tencent.modelncnn;
import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.view.Surface;

public class ModelNcnn
{
    // 实时检测（相机流）
    public native boolean loadModel(AssetManager mgr, int modelid, int cpugpu);
    public native boolean openCamera(int facing);
    public native boolean closeCamera();
    public native boolean setOutputWindow(Surface surface);

    // 图像检测（离线单图），
    // detectImage 返回每个目标的类别 id（下标与 model.cpp 的 class_names 一致），失败返回 null
    public native boolean loadImageModel(AssetManager mgr, int modelid, int cpugpu);
    public native int[] detectImage(Bitmap bitmap);
    public native boolean releaseImageModel();

    static {
        System.loadLibrary("modelncnn");
    }
}
